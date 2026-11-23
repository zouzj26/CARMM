import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool


class GINConv(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.eps = nn.Parameter(torch.tensor([0.0]))

    def forward(
        self,
        x,
        edge_index,
        message_prompt=False,
        message_scale=False,
    ):
        aggregated = self.propagate(
            edge_index,
            x=x,
            edge_attr=message_prompt,
            message_scale=message_scale,
        )
        return self.mlp((1 + self.eps) * x + aggregated)

    def message(self, x_j, edge_attr, message_scale):
        if edge_attr is not False:
            if message_scale is not False:
                x_j = message_scale * x_j
            return F.relu(x_j + edge_attr)
        return F.relu(x_j)


class GIN(nn.Module):
    def __init__(self, num_layer, input_dim, hidden_dim, drop_ratio=0.5):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1")

        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        self.convs.append(GINConv(input_dim, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layer - 1):
            self.convs.append(GINConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, data, prompt_type=None, prompt=False, pooling=False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        h_list = [x]
        graph_contexts = []

        for layer in range(self.num_layer):
            layer_x = h_list[layer]
            message_prompt = False
            message_scale = False

            if prompt_type in [
                "CAMP",
                "CARMMPrompt",
                "PCMMOnlyPrompt",
            ]:
                graph_contexts.append(global_mean_pool(layer_x, batch))
                message_prompt = prompt.get_prompt(
                    layer_x,
                    edge_index,
                    layer=layer,
                    batch=batch,
                    graph_contexts=graph_contexts,
                )
                if prompt_type in ("CARMMPrompt", "PCMMOnlyPrompt"):
                    message_scale = prompt.get_message_scale(
                        message_prompt, layer=layer
                    )
            elif prompt_type in ["SharedAdditivePrompt", "EndpointRoutedPrompt"]:
                message_prompt = prompt.get_prompt(
                    layer_x, edge_index, layer=layer, batch=batch
                )

            x = self.convs[layer](
                layer_x,
                edge_index,
                message_prompt,
                message_scale=message_scale,
            )
            x = self.batch_norms[layer](x)
            if layer == self.num_layer - 1:
                x = F.dropout(x, self.drop_ratio, training=self.training)
            else:
                x = F.dropout(
                    F.relu(x), self.drop_ratio, training=self.training
                )
            h_list.append(x)

        node_emb = h_list[-1]
        if pooling == "mean":
            return global_mean_pool(node_emb, batch)
        return node_emb


from collections.abc import Mapping
from pathlib import Path

from prompt import CAMP, CARMMPrompt, EndpointRoutedPrompt


class PCMMOnlyPrompt(EndpointRoutedPrompt):
    """PCMM-only ablation with additive prompt injection and feature-wise modulation."""

    def __init__(self, dim_list, num_anchors, eps=1e-6):
        super().__init__(dim_list, num_anchors)
        self.eps = eps
        self.message_strength = nn.ParameterList([
            nn.Parameter(torch.zeros(1)) for _ in dim_list
        ])

    get_message_scale = CARMMPrompt.get_message_scale


class GraphModel(nn.Module):
    def __init__(self, input_dim, classes, config, variant="full", pretrained=None, device="cpu"):
        super().__init__()
        if variant not in ("full", "camp_only", "pcmm_only", "neither"):
            raise ValueError("Unsupported graph variant: " + str(variant))
        self.variant = variant
        self.encoder = GIN(
            config["num_layers"], input_dim, config["hidden_dim"],
            drop_ratio=config["dropout"],
        )
        if pretrained is not None:
            state = (
                torch.load(pretrained, map_location="cpu", weights_only=True)
                if isinstance(pretrained, (str, Path)) else pretrained
            )
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.to(device)
        # Keep the historical encoder -> classifier -> prompt initialization order.
        self.classifier = nn.Linear(config["hidden_dim"], classes).to(device)
        dims = [input_dim] + [config["hidden_dim"]] * (config["num_layers"] - 1)
        carmm = dict(config["carmm_config"])
        if variant == "full":
            self.prompt = CARMMPrompt(dims, config["num_anchors"], **carmm)
            self.prompt_type = "CARMMPrompt"
        elif variant == "camp_only":
            self.prompt = CAMP(dims, config["num_anchors"], **carmm)
            self.prompt_type = "CAMP"
        elif variant == "pcmm_only":
            self.prompt = PCMMOnlyPrompt(dims, config["num_anchors"], eps=carmm.get("eps", 1e-6))
            self.prompt_type = "PCMMOnlyPrompt"
        else:
            self.prompt = EndpointRoutedPrompt(dims, config["num_anchors"])
            self.prompt_type = "EndpointRoutedPrompt"
        self.prompt.to(device)

    def forward(self, batch):
        return self.classifier(
            self.encoder(batch, self.prompt_type, self.prompt, pooling="mean")
        )

    def adaptation_parameters(self):
        """Exclude encoder parameters without disabling encoder gradients or BN."""
        return list(self.classifier.parameters()) + list(self.prompt.parameters())

    def load_checkpoint(self, saved):
        """Load a full package state or separate legacy encoder/prompt/head states."""
        if not isinstance(saved, Mapping):
            raise TypeError("Expected a loaded checkpoint mapping.")
        if isinstance(saved.get("model"), Mapping):
            self.load_state_dict(saved["model"], strict=True)
        else:
            required = ("gnn", "prompt", "classifier")
            if not all(key in saved for key in required):
                raise ValueError("Checkpoint requires model or gnn/prompt/classifier states.")
            self.encoder.load_state_dict(saved["gnn"], strict=True)
            self.prompt.load_state_dict(saved["prompt"], strict=True)
            self.classifier.load_state_dict(saved["classifier"], strict=True)
        return self


def build(input_dim, classes, config, variant="full", pretrained=None, device="cpu"):
    return GraphModel(input_dim, classes, config, variant, pretrained, device)
