import hashlib
import math
import random

import torch

from .protocol import CORRUPTION_LEVELS


def condition_seed(base_seed, dataset, split_seed, corruption, rate, replica):
    payload = (
        f"{base_seed}|{dataset}|{split_seed}|{corruption}|"
        f"{rate:.8f}|{replica}"
    ).encode("ascii")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _rounded_count(rate, total):
    return min(total, int(math.floor(rate * total + 0.5)))


def _canonical_pairs(edge_index):
    pairs = set()
    for src, dst in edge_index.t().tolist():
        if src != dst:
            pairs.add((min(src, dst), max(src, dst)))
    return pairs


def assert_undirected(graphs):
    for graph_index, graph in enumerate(graphs):
        directed = set(map(tuple, graph.edge_index.t().tolist()))
        for src, dst in directed:
            if src != dst and (dst, src) not in directed:
                raise ValueError(
                    f"Graph {graph_index} contains an unpaired edge "
                    f"{src}->{dst}; paired undirected corruption is undefined"
                )


def validate_categorical_features(graphs, name="dataset"):
    feature_dim = None
    for graph_index, graph in enumerate(graphs):
        if graph.x is None or graph.x.dim() != 2 or graph.x.size(1) < 2:
            raise ValueError(
                f"{name} graph {graph_index} does not contain a categorical "
                "one-hot node feature matrix"
            )
        if feature_dim is None:
            feature_dim = graph.x.size(1)
        elif graph.x.size(1) != feature_dim:
            raise ValueError("Node feature dimensions are inconsistent")

        x = graph.x.detach().cpu().float()
        binary = torch.logical_or(
            torch.isclose(x, torch.zeros_like(x)),
            torch.isclose(x, torch.ones_like(x)),
        )
        row_sum = x.sum(dim=1)
        if not bool(binary.all()) or not bool(
            torch.isclose(row_sum, torch.ones_like(row_sum)).all()
        ):
            raise ValueError(
                f"{name} graph {graph_index} is not one-hot categorical; "
                "category replacement would not be semantically valid"
            )
    return feature_dim


def empirical_category_distribution(train_graphs):
    feature_dim = validate_categorical_features(train_graphs, "training set")
    counts = torch.zeros(feature_dim, dtype=torch.float64)
    for graph in train_graphs:
        labels = graph.x.argmax(dim=1).cpu()
        counts += torch.bincount(labels, minlength=feature_dim).double()
    if int((counts > 0).sum()) < 2:
        raise ValueError(
            "Fewer than two node categories occur in the training set; "
            "category replacement excluding the original class is undefined"
        )
    return counts / counts.sum(), counts


def _apply_edge_mask(graph, keep_mask):
    original_edges = graph.edge_index.size(1)
    graph.edge_index = graph.edge_index[:, keep_mask]
    if getattr(graph, "edge_attr", None) is not None:
        if graph.edge_attr.size(0) != original_edges:
            raise ValueError("edge_attr is not aligned with edge_index")
        graph.edge_attr = graph.edge_attr[keep_mask]


def _append_undirected_edges(graph, pairs):
    if not pairs:
        return
    directed = []
    for src, dst in sorted(pairs):
        directed.extend(((src, dst), (dst, src)))
    added = torch.tensor(
        directed,
        dtype=graph.edge_index.dtype,
        device=graph.edge_index.device,
    ).t().contiguous()
    graph.edge_index = torch.cat((graph.edge_index, added), dim=1)

    if getattr(graph, "edge_attr", None) is not None:
        shape = (added.size(1),) + tuple(graph.edge_attr.shape[1:])
        padding = graph.edge_attr.new_zeros(shape)
        graph.edge_attr = torch.cat((graph.edge_attr, padding), dim=0)


def _sample_nonedges(num_nodes, existing, target, rng):
    total_possible = num_nodes * (num_nodes - 1) // 2
    available = total_possible - len(existing)
    target = min(target, available)
    if target <= 0:
        return set()

    chosen = set()
    acceptance = available / max(total_possible, 1)
    max_attempts = max(1000, int(20 * target / max(acceptance, 1e-6)))
    attempts = 0
    while len(chosen) < target and attempts < max_attempts:
        src = rng.randrange(num_nodes)
        dst = rng.randrange(num_nodes - 1)
        if dst >= src:
            dst += 1
        pair = (min(src, dst), max(src, dst))
        if pair not in existing:
            chosen.add(pair)
        attempts += 1

    if len(chosen) < target:
        needed = target - len(chosen)
        reservoir = []
        seen = 0
        for src in range(num_nodes):
            for dst in range(src + 1, num_nodes):
                pair = (src, dst)
                if pair in existing or pair in chosen:
                    continue
                seen += 1
                if len(reservoir) < needed:
                    reservoir.append(pair)
                else:
                    position = rng.randrange(seen)
                    if position < needed:
                        reservoir[position] = pair
        chosen.update(reservoir)

    if len(chosen) != target:
        raise RuntimeError("Failed to sample the requested non-adjacent pairs")
    return chosen


def _replace_categories(x, indices, probabilities, rng):
    labels = x.argmax(dim=1).tolist()
    base_weights = probabilities.tolist()
    for node_index in indices:
        original = labels[node_index]
        weights = list(base_weights)
        weights[original] = 0.0
        if sum(weights) <= 0.0:
            raise ValueError(
                "No alternative category has positive training-set probability"
            )
        replacement = rng.choices(
            range(len(weights)), weights=weights, k=1
        )[0]
        x[node_index].zero_()
        x[node_index, replacement] = 1


def corrupt_graphs(graphs, corruption, rate, seed, category_probabilities):
    if corruption not in CORRUPTION_LEVELS:
        raise ValueError(f"Unsupported corruption: {corruption}")
    if rate <= 0.0:
        raise ValueError("corrupt_graphs expects a strictly positive rate")

    rng = random.Random(int(seed))
    output = []
    nodes_total = 0
    nodes_changed = 0
    pairs_before = 0
    pairs_changed = 0

    for original in graphs:
        graph = original.clone()
        num_nodes = int(graph.num_nodes)
        nodes_total += num_nodes

        if corruption in {"node_mask", "category_replace"}:
            changed = _rounded_count(rate, num_nodes)
            indices = rng.sample(range(num_nodes), changed)
            if corruption == "node_mask":
                graph.x[indices] = 0
            else:
                _replace_categories(
                    graph.x, indices, category_probabilities, rng
                )
            nodes_changed += changed
        else:
            existing = _canonical_pairs(graph.edge_index)
            pairs_before += len(existing)
            requested = _rounded_count(rate, len(existing))
            if corruption == "edge_delete":
                selected = set(rng.sample(sorted(existing), requested))
                keep = []
                for src, dst in graph.edge_index.t().tolist():
                    pair = (min(src, dst), max(src, dst))
                    keep.append(src == dst or pair not in selected)
                keep_mask = torch.tensor(
                    keep,
                    dtype=torch.bool,
                    device=graph.edge_index.device,
                )
                _apply_edge_mask(graph, keep_mask)
                pairs_changed += len(selected)
            else:
                selected = _sample_nonedges(
                    num_nodes, existing, requested, rng
                )
                _append_undirected_edges(graph, selected)
                pairs_changed += len(selected)

        output.append(graph)

    denominator = (
        nodes_total
        if corruption in {"node_mask", "category_replace"}
        else pairs_before
    )
    changed = (
        nodes_changed
        if corruption in {"node_mask", "category_replace"}
        else pairs_changed
    )
    stats = {
        "nodes_total": nodes_total,
        "nodes_changed": nodes_changed,
        "undirected_pairs_before": pairs_before,
        "edge_pairs_changed": pairs_changed,
        "achieved_rate": changed / denominator if denominator else 0.0,
    }
    return output, stats


def graph_collection_fingerprint(graphs):
    digest = hashlib.sha256()
    for index, graph in enumerate(graphs):
        digest.update(str(index).encode("ascii"))
        for name, tensor in (
            ("x", graph.x),
            ("edge_index", graph.edge_index),
            ("y", graph.y),
        ):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()
