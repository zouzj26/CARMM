"""Read existing TU caches and ordered splits without downloading or processing."""

import json
from pathlib import Path

from torch_geometric.datasets import TUDataset


DATASETS = ("ENZYMES", "DD", "NCI1", "NCI109", "Mutagenicity")


class _CachedTUDataset(TUDataset):
    def _download(self):
        # A processed cache is sufficient; never invoke PyG's download machinery.
        pass

    def _process(self):
        if not Path(self.processed_paths[0]).is_file():
            raise FileNotFoundError("Existing processed TU cache required: " + self.processed_paths[0])


def _read_split(split_file):
    if split_file is None:
        raise ValueError("An existing ordered split JSON is required.")
    raw = json.loads(Path(split_file).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Split JSON must be an object.")
    split = raw.get("split", raw)
    keys = ("train", "test", "unused")
    if not isinstance(split, dict) or any(key not in split for key in keys):
        raise ValueError("Split JSON requires train, test and unused lists; missing lists are never generated.")
    result = {}
    for key in keys:
        values = split[key]
        if not isinstance(values, list) or any(type(value) is not int for value in values):
            raise ValueError("Split " + key + " must be a list of integer graph indices.")
        if len(values) != len(set(values)):
            raise ValueError("Duplicate graph index in split " + key + ".")
        result[key] = list(values)
    groups = [set(result[key]) for key in keys]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("Graph train/test/unused splits overlap.")
    if not result["test"]:
        raise ValueError("Graph test split must not be empty.")
    return result


def load(data_root, dataset, split_file, shots, cache=None):
    """Return train, test, width, classes, split; cache is unused for whole graphs."""
    if dataset not in DATASETS:
        raise ValueError("Unsupported graph dataset: " + str(dataset))
    if type(shots) is not int or shots < 1:
        raise ValueError("shots must be a positive integer.")
    split = _read_split(split_file)
    root = Path(data_root)
    candidates = (root / "data" / "TUDataset", root / "TUDataset", root)
    tu_root = next((path for path in candidates if (path / dataset / "processed" / "data.pt").is_file()), None)
    if tu_root is None:
        raise FileNotFoundError("Existing processed TU cache required for " + dataset + "; downloads and reprocessing are disabled.")
    graphs = _CachedTUDataset(
        str(tu_root), name=dataset, use_node_attr=False, use_edge_attr=False,
    )
    indices = [index for values in split.values() for index in values]
    if any(index < 0 or index >= len(graphs) for index in indices):
        raise ValueError("Graph split contains an out-of-range index.")
    if set(indices) != set(range(len(graphs))):
        raise ValueError("Graph train/test/unused lists must partition the existing dataset.")
    classes = graphs.num_classes
    labels = graphs.y.view(-1).tolist()
    counts = [sum(int(labels[index]) == label for index in split["train"]) for label in range(classes)]
    if counts != [shots] * classes:
        raise ValueError("Expected exactly " + str(shots) + " training graphs per class, found " + str(counts) + ".")
    train = [graphs[index] for index in split["train"]]
    test = [graphs[index] for index in split["test"]]
    return train, test, graphs.num_features, classes, split
