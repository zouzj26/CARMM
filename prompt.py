import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.inits import glorot


class SharedAdditivePrompt(nn.Module):
    def __init__(self, dim_list):
        super().__init__()
        self.global_prompt = nn.ParameterList([
            nn.Parameter(torch.empty(1, dim)) for dim in dim_list
        ])
        self.reset_parameters()

    def reset_parameters(self):
        for prompt in self.global_prompt:
            glorot(prompt)

    def get_prompt(self, x, edge_index, layer, batch=None, graph_contexts=None):
        return self.global_prompt[layer]


class EndpointRoutedPrompt(nn.Module):
    def __init__(self, dim_list, num_anchors):
        super().__init__()
        self.anchor_prompt = nn.ParameterList([
            nn.Parameter(torch.empty(num_anchors, dim)) for dim in dim_list
        ])
        self.w = nn.ModuleList([
            nn.Linear(2 * dim, num_anchors) for dim in dim_list
        ])
        self.reset_parameters()

    def reset_parameters(self):
        for anchor in self.anchor_prompt:
            glorot(anchor)
        for router in self.w:
            router.reset_parameters()

    def get_prompt(self, x, edge_index, layer, batch=None, graph_contexts=None):
        src, dst = edge_index
        combined_x = torch.cat([x[src], x[dst]], dim=1)
        anchor_weight = F.softmax(
            F.leaky_relu(self.w[layer](combined_x)), dim=1
        )
        return anchor_weight.mm(self.anchor_prompt[layer])


class CAMP(nn.Module):
    """CAMP adapts shared anchors using compatibility-weighted summaries across propagation depths."""

    def __init__(
        self,
        dim_list,
        num_anchors,
        mod_scale=0.5,
        history_scale=0.5,
        history_init=0.05,
        eps=1e-6,
    ):
        super().__init__()
        if len(dim_list) < 1:
            raise ValueError("dim_list must contain at least one layer")
        if not 0.0 < mod_scale <= 1.0:
            raise ValueError("mod_scale must be in (0, 1]")
        if not 0.0 < history_scale <= 1.0:
            raise ValueError("history_scale must be in (0, 1]")
        if abs(history_init) >= history_scale:
            raise ValueError("abs(history_init) must be smaller than history_scale")
        if len(dim_list) > 2 and len(set(dim_list[1:])) != 1:
            raise ValueError(
                "This implementation expects all hidden GNN layers to share one dimension"
            )

        self.dim_list = list(dim_list)
        self.num_layers = len(dim_list)
        self.num_anchors = num_anchors
        self.mod_scale = mod_scale
        self.history_scale = history_scale
        self.eps = eps

        # Initialize the shared anchors and endpoint routers before the context parameters.
        self.anchor_prompt = nn.ParameterList([
            nn.Parameter(torch.empty(num_anchors, dim)) for dim in dim_list
        ])
        self.w = nn.ModuleList([
            nn.Linear(2 * dim, num_anchors) for dim in dim_list
        ])
        self._reset_base_parameters()

        # Added modules must not advance the RNG stream seen by later code.
        rng_state = torch.get_rng_state()

        self.graph_modulator = nn.ModuleList([
            nn.Linear(dim, num_anchors) for dim in dim_list
        ])

        self.input_context_proj = None
        if self.num_layers > 1 and dim_list[0] != dim_list[1]:
            self.input_context_proj = nn.Linear(
                dim_list[0], dim_list[1], bias=False
            )

        # Layer l has l historical scales: 0, ..., l-1.
        self.history_prior = nn.ParameterList([
            nn.Parameter(torch.zeros(layer))
            for layer in range(1, self.num_layers)
        ])
        self.compatibility_strength = nn.ParameterList([
            nn.Parameter(torch.zeros(1))
            for _ in range(1, self.num_layers)
        ])

        initial_bias = math.atanh(history_init / history_scale)
        self.history_bias = nn.ParameterList([
            nn.Parameter(torch.full((1,), initial_bias))
            for _ in range(1, self.num_layers)
        ])
        self.history_context_strength = nn.ParameterList([
            nn.Parameter(torch.zeros(1))
            for _ in range(1, self.num_layers)
        ])

        self._reset_added_parameters()
        torch.set_rng_state(rng_state)

    def _reset_base_parameters(self):
        for anchor in self.anchor_prompt:
            glorot(anchor)
        for router in self.w:
            router.reset_parameters()

    def _reset_added_parameters(self):
        for modulator in self.graph_modulator:
            nn.init.zeros_(modulator.weight)
            nn.init.zeros_(modulator.bias)
        if self.input_context_proj is not None:
            nn.init.xavier_uniform_(self.input_context_proj.weight)

    def _align_history(self, context, target_dim, source_layer):
        if context.size(1) == target_dim:
            return context
        if source_layer == 0 and self.input_context_proj is not None:
            aligned = self.input_context_proj(context)
            if aligned.size(1) == target_dim:
                return aligned
        raise ValueError(
            f"Cannot align layer {source_layer} context from "
            f"{context.size(1)} to {target_dim} dimensions"
        )

    def _fuse_contexts(self, graph_contexts, layer):
        current = graph_contexts[layer]
        if layer == 0:
            return current

        current_rms = torch.sqrt(
            current.pow(2).mean(dim=1, keepdim=True) + self.eps
        )
        calibrated_history = []
        compatibility = []

        for source_layer in range(layer):
            aligned = self._align_history(
                graph_contexts[source_layer], current.size(1), source_layer
            )
            history_rms = torch.sqrt(
                aligned.pow(2).mean(dim=1, keepdim=True) + self.eps
            )
            calibrated = aligned * (current_rms / history_rms)
            calibrated_history.append(calibrated)
            compatibility.append(
                F.cosine_similarity(
                    current, calibrated, dim=1, eps=self.eps
                )
            )

        history_tensor = torch.stack(calibrated_history, dim=1)
        compatibility_tensor = torch.stack(compatibility, dim=1)

        index = layer - 1
        scale_logits = (
            self.history_prior[index].unsqueeze(0)
            + self.compatibility_strength[index] * compatibility_tensor
        )
        scale_weight = F.softmax(scale_logits, dim=1)

        history = (scale_weight.unsqueeze(-1) * history_tensor).sum(dim=1)
        mean_compatibility = (
            scale_weight * compatibility_tensor
        ).sum(dim=1, keepdim=True)
        history_gate = self.history_scale * torch.tanh(
            self.history_bias[index]
            + self.history_context_strength[index] * mean_compatibility
        )

        return current + history_gate * history

    def get_prompt(
        self,
        x,
        edge_index,
        layer,
        batch=None,
        graph_contexts=None,
    ):
        src, dst = edge_index
        combined_x = torch.cat([x[src], x[dst]], dim=1)
        anchor_weight = F.softmax(
            F.leaky_relu(self.w[layer](combined_x)), dim=1
        )

        if graph_contexts is None:
            if layer != 0:
                raise ValueError("graph_contexts are required for layer > 0")
            if batch is None:
                graph_contexts = [x.mean(dim=0, keepdim=True)]
            else:
                graph_contexts = [global_mean_pool(x, batch)]

        fused_context = self._fuse_contexts(graph_contexts, layer)
        graph_score = self.graph_modulator[layer](fused_context)
        graph_scale = 1.0 + self.mod_scale * torch.tanh(graph_score)

        if batch is None:
            edge_graph = edge_index.new_zeros(edge_index.size(1))
        else:
            edge_graph = batch[src]

        conditioned_weight = anchor_weight * graph_scale[edge_graph]
        return conditioned_weight.mm(self.anchor_prompt[layer])


class CARMMPrompt(CAMP):
    """CAMP with identity-initialized prompt-conditioned message modulation."""

    def __init__(
        self,
        dim_list,
        num_anchors,
        mod_scale=0.5,
        history_scale=0.5,
        history_init=0.05,
        eps=1e-6,
    ):
        super().__init__(
            dim_list=dim_list,
            num_anchors=num_anchors,
            mod_scale=mod_scale,
            history_scale=history_scale,
            history_init=history_init,
            eps=eps,
        )

        # One zero-initialized scalar per GNN layer. No random draw is added,
        # so CAMP's initialization and external RNG stream remain unchanged.
        self.message_strength = nn.ParameterList([
            nn.Parameter(torch.zeros(1)) for _ in dim_list
        ])

    def get_message_scale(self, message_prompt, layer):
        """Construct an edge-specific feature-wise scale in the interval (0, 2)."""
        normalized_prompt = F.layer_norm(
            message_prompt,
            normalized_shape=(message_prompt.size(1),),
            weight=None,
            bias=None,
            eps=self.eps,
        )
        prompt_channel_state = torch.tanh(normalized_prompt)
        strength = torch.tanh(self.message_strength[layer])
        return 1.0 + strength * prompt_channel_state
