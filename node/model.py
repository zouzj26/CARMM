"""Original final Node computation with a thin package interface."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, inits
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.utils import add_self_loops, degree

from prompt import CARMMPrompt, EndpointRoutedPrompt


class GCNConv(MessagePassing):
    def __init__(self, input_dim, output_dim):
        super().__init__(aggr='add')
        self.lin = Linear(input_dim, output_dim, bias=False, weight_initializer='glorot')
        self.bias = nn.Parameter(torch.empty(output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()
        inits.zeros(self.bias)

    def forward(self, x, edges_with_loops, message_prompt=False, message_scale=False):
        src, dst = edges_with_loops
        inv = degree(dst, x.size(0), dtype=x.dtype).pow(-0.5)
        norm = inv[src] * inv[dst]
        return self.propagate(edges_with_loops, size=(x.size(0), x.size(0)), x=x,
                              norm=norm, edge_attr=message_prompt, scale=message_scale) + self.bias

    def message(self, x_j, norm, edge_attr, scale):
        if scale is not False:
            x_j = scale * x_j
        if edge_attr is not False:
            x_j = x_j + edge_attr
        return norm.view(-1, 1) * self.lin(x_j)


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=128, drop_ratio=0.5):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.drop_ratio = drop_ratio

    def forward(self, data, variant, prompt, pooling='mean'):
        x, batch = data.x, data.batch
        batch_size = data.num_graphs
        # Preserve the original edge order and append one self-loop per node, including nodes with existing loops.
        edges, _ = add_self_loops(data.edge_index, num_nodes=x.size(0))
        contexts = []
        for layer, conv in enumerate([self.conv1, self.conv2]):
            p, scale = False, False
            if variant == 'endpoint_routed':
                p = prompt.get_prompt(x, data.edge_index, layer)
            elif variant == 'full':
                contexts.append(global_mean_pool(x, batch, size=batch_size))
                p = prompt.get_prompt(x, edges, layer, batch=batch, graph_contexts=contexts)
                scale = prompt.get_message_scale(p, layer)
            x = conv(x, edges, p, scale)
            if layer == 0:
                x = F.dropout(F.relu(x), p=self.drop_ratio, training=self.training)
        if pooling == 'mean':
            return global_mean_pool(x, batch.long(), size=batch_size)
        return x


def centers(data):
    local=data.target_node.reshape(-1).long()
    sizes=data.ptr[1:]-data.ptr[:-1]
    if local.shape!=sizes.shape or bool(((local<0)|(local>=sizes)).any()):
        raise ValueError('One valid center per independent subgraph is required')
    return data.ptr[:-1]+local


class ContextAlpha(nn.Module):
    def __init__(self,initial=0.0):
        super().__init__()
        self.alpha=nn.Parameter(torch.tensor(float(initial),dtype=torch.float32))


class ContextPromptView:
    def __init__(self,prompt,alpha,indices):
        self.prompt,self.alpha,self.indices=prompt,alpha,indices
        self.seen=set()

    def get_prompt(self,x,edge_index,layer,batch=None,graph_contexts=None):
        if graph_contexts is None or layer in self.seen:
            raise RuntimeError('Each depth must contribute its current context exactly once')
        self.seen.add(layer)
        current=graph_contexts[layer]
        center=x.index_select(0,self.indices)
        assert current.shape==center.shape
        # The local history list retains previous center-aware summaries.
        graph_contexts[layer]=current+self.alpha*center
        return self.prompt.get_prompt(x,edge_index,layer,batch=batch,graph_contexts=graph_contexts)

    def get_message_scale(self,prompt,layer):
        return self.prompt.get_message_scale(prompt,layer)


class ContextGCN(nn.Module):
    def __init__(self,backbone,context):
        super().__init__()
        self.backbone,self.context=backbone,context

    def forward(self,data,variant,prompt,pooling='mean'):
        if variant!='full':raise ValueError('Expected full internal propagation')
        view=ContextPromptView(prompt,self.context.alpha,centers(data))
        return self.backbone(data,variant,view,pooling=pooling)


class NodeCARMMPrompt(CARMMPrompt):
    def __init__(self, *args, camp=True, pcmm=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.camp_enabled, self.pcmm_enabled = bool(camp), bool(pcmm)
        for name, parameter in self.named_parameters():
            inactive_camp = not camp and not name.startswith(('anchor_prompt.', 'w.', 'message_strength.'))
            inactive_pcmm = not pcmm and name.startswith('message_strength.')
            if inactive_camp or inactive_pcmm:
                parameter.requires_grad_(False)

    def get_prompt(self, x, edge_index, layer, batch=None, graph_contexts=None):
        if self.camp_enabled:
            return super().get_prompt(x, edge_index, layer, batch=batch, graph_contexts=graph_contexts)
        return EndpointRoutedPrompt.get_prompt(self, x, edge_index, layer, batch=batch, graph_contexts=graph_contexts)

    def get_message_scale(self, message_prompt, layer):
        return super().get_message_scale(message_prompt, layer) if self.pcmm_enabled else False


class SuiteGCN(ContextGCN):
    def forward(self, data, variant, prompt, pooling='mean'):
        assert variant == 'full' and pooling == 'mean'
        if prompt.camp_enabled:
            return super().forward(data, variant, prompt, pooling=pooling)
        return self.backbone(data, 'full', prompt, pooling='mean')


class NodeModel(SuiteGCN):
    def __init__(self, encoder, classifier, prompt, context):
        super().__init__(encoder, context)
        self.classifier = classifier
        self.prompt = prompt

    @property
    def encoder(self):
        return self.backbone

    def forward(self, batch):
        return self.classifier(super().forward(batch, 'full', self.prompt, pooling='mean'))

    def adaptation_parameters(self):
        return (list(self.classifier.parameters())
                + [p for p in self.prompt.parameters() if p.requires_grad]
                + [p for p in self.context.parameters() if p.requires_grad])

    def load_checkpoint(self, saved):
        """Load a trusted final-version checkpoint, without changing model mode."""
        if isinstance(saved, (str, Path)):
            saved = torch.load(saved, map_location='cpu', weights_only=True)
        if not isinstance(saved, Mapping):
            raise TypeError('Expected a checkpoint mapping or path')
        if isinstance(saved.get('model'), Mapping):
            self.load_state_dict(saved['model'], strict=True)
        else:
            required = ('gnn', 'context', 'prompt', 'classifier')
            if not all(key in saved for key in required):
                raise ValueError('Expected model or gnn/context/prompt/classifier state dictionaries')
            self.encoder.load_state_dict(saved['gnn'], strict=True)
            self.context.load_state_dict(saved['context'], strict=True)
            self.prompt.load_state_dict(saved['prompt'], strict=True)
            self.classifier.load_state_dict(saved['classifier'], strict=True)
        return self


def build(input_dim, classes, config, variant='full', pretrained=None, device='cpu'):
    """Use a resolved flat config; preserve encoder, head, prompt, alpha initialization."""
    modules = {
        'full': dict(camp=True, pcmm=True),
        'camp_only': dict(camp=True, pcmm=False),
        'pcmm_only': dict(camp=False, pcmm=True),
        'both_off': dict(camp=False, pcmm=False),
        'neither': dict(camp=False, pcmm=False),
    }
    if variant not in modules:
        raise ValueError('Unknown Node variant: ' + str(variant))
    if config.get('hidden_dim', 128) != 128 or config.get('num_layers', 2) != 2:
        raise ValueError('Final Node CARMM uses two GCN layers with width 128')
    if config.get('pooling', 'mean') != 'mean':
        raise ValueError('Final Node readout must be mean')
    if config.get('context_alpha_initial', 0.0) != 0.0:
        raise ValueError('Final context alpha starts at zero')
    encoder = GCN(input_dim, 128, 128, drop_ratio=config['dropout'])
    if pretrained is not None:
        state = (torch.load(pretrained, map_location='cpu', weights_only=True)
                 if isinstance(pretrained, (str, Path)) else pretrained)
        encoder.load_state_dict(state, strict=True)
    encoder.to(device)
    classifier = nn.Linear(128, classes).to(device)
    prompt_config = dict(config['carmm_config'])
    prompt_config.setdefault('eps', config.get('eps', 1e-6))
    prompt = NodeCARMMPrompt([input_dim, 128], config['num_anchors'],
                            **prompt_config, **modules[variant]).to(device)
    context = ContextAlpha(0.).to(device)
    context.alpha.requires_grad_(modules[variant]['camp'])
    return NodeModel(encoder, classifier, prompt, context)
