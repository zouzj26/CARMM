"""Evaluate fixed clean checkpoints under input-local corruptions."""

import csv
import importlib
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from training import evaluate
from utils import PRETRAINS, digest_file, digest_json, set_seed, write_json


def checkpoint_identity(saved, args, split):
    job = saved.get("job", {})
    for key in ("task", "dataset", "pretrain", "seed", "shots"):
        expected = saved.get(key, job.get(key))
        if key == "pretrain":
            expected = PRETRAINS.get(expected, expected)
        if expected is not None and expected != getattr(args, key):
            raise ValueError("Checkpoint metadata differs from this experiment: " + key)
    expected_split = saved.get("split_sha256", job.get("split_sha256"))
    if expected_split is not None and expected_split != digest_json(split):
        raise ValueError("Checkpoint split fingerprint differs from the supplied split.")
    for key in ("train", "test"):
        indices = saved.get(key + "_indices")
        if indices is not None and list(indices) != split[key]:
            raise ValueError("Checkpoint ordered " + key + " indices differ from the supplied split.")
    checkpoint_config = saved.get("config", job.get("config"))
    if checkpoint_config:
        for key in ("lr", "weight_decay", "dropout", "num_anchors"):
            if key in checkpoint_config and checkpoint_config[key] != args.config[key]:
                raise ValueError("Checkpoint configuration differs: " + key)
        carmm = dict(checkpoint_config.get("carmm_config", {}))
        for key in ("mod_scale", "history_scale", "history_init", "eps"):
            value = carmm.get(key, checkpoint_config.get(key))
            if value is not None and value != args.config["carmm_config"].get(key, args.config.get(key, 1e-6)):
                raise ValueError("Checkpoint prompt configuration differs: " + key)


def checkpoint_accuracy(saved):
    for key in ("accuracy_percent", "peak_test_accuracy_pct", "peak_accuracy_percent"):
        if key in saved:
            return float(saved[key])
    if "clean_accuracy" in saved:
        return 100.0 * float(saved["clean_accuracy"])
    return None


class CorruptedContexts(torch.utils.data.Dataset):
    def __init__(self, original, train, dataset, seed):
        self.original, self.graph = original, original.data
        self.dataset, self.seed = dataset, seed
        self.condition = None
        self.donors = torch.unique(torch.cat([train.record(i)["subset"] for i in range(len(train))]), sorted=True)

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index):
        from node.corruption.rules import perturb
        record = self.original.record(index)
        edge_index, mask, replacement, donors, _ = perturb(
            record, self.graph.x, self.donors, self.dataset, self.seed,
            self.condition, self.graph.is_directed())
        features = self.graph.x[record["subset"]].clone()
        features[mask] = 0
        features[replacement] = self.graph.x[donors]
        return Data(x=features, edge_index=edge_index, y=self.graph.y[int(record["node"])].view(1),
                    target_node=int(record["target_node"]))


def evaluate_corruptions(args):
    set_seed(args.seed, args.config.get("torch_threads", 1))
    train, test, width, classes, split = args.data_module.load(
        args.data_root, args.dataset, args.split, args.shots, cache=args.cache)
    device = torch.device(args.device)
    model = args.model_module.build(width, classes, args.config, variant="full",
                                    pretrained=args.pretrained, device=device)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if saved.get("scope") == "cost_only_no_accuracy_selection":
        raise ValueError("Corruption evaluation needs a clean peak checkpoint, not a cost checkpoint.")
    checkpoint_identity(saved, args, split)
    model.load_checkpoint(saved)
    clean_loader = DataLoader(test, batch_size=args.config["batch_size"], shuffle=False,
                              generator=torch.Generator().manual_seed(0), num_workers=0)
    clean_accuracy = evaluate(model, clean_loader, device)
    expected = checkpoint_accuracy(saved)
    if expected is not None and abs(clean_accuracy - float(expected)) > 1e-7:
        raise RuntimeError("The clean checkpoint does not replay on the supplied test split.")
    protocol = importlib.import_module(args.task + ".corruption.protocol")
    families = list(protocol.CORRUPTION_LEVELS) if args.family == "all" else [args.family]
    if any(family not in protocol.CORRUPTION_LEVELS for family in families):
        raise ValueError("This corruption family does not belong to the selected task.")
    if args.task == "graph":
        from graph.corruption.corruptions import (assert_undirected, condition_seed, corrupt_graphs,
                                                  empirical_category_distribution)
        assert_undirected(test)
        probabilities = empirical_category_distribution(train)[0] if "category_replace" in families else None
    else:
        perturbed = CorruptedContexts(test, train, args.dataset, args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    fields = ["family", "rate", "replica", "accuracy_percent"]
    with (output / "corruptions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for family in families:
            for rate in protocol.CORRUPTION_LEVELS[family]:
                for replica in range(args.replicas if rate else 1):
                    if not rate:
                        accuracy = clean_accuracy
                    else:
                        if args.task == "graph":
                            seed = condition_seed(args.base_seed, args.dataset, args.seed, family, rate, replica)
                            current, _ = corrupt_graphs(test, family, rate, seed, probabilities)
                        else:
                            perturbed.condition = dict(family=family, rate=rate, replica=replica)
                            current = perturbed
                        loader = DataLoader(current, batch_size=args.config["batch_size"], shuffle=False,
                                            generator=torch.Generator().manual_seed(0), num_workers=0)
                        accuracy = evaluate(model, loader, device)
                    writer.writerow(dict(family=family, rate=rate, replica=replica, accuracy_percent=accuracy))
                    stream.flush()
    write_json(output / "result.json", dict(task=args.task, dataset=args.dataset, pretrain=args.pretrain,
        seed=args.seed, shots=args.shots, config=args.config, clean_accuracy_percent=clean_accuracy,
        clean_replay_verified=expected is not None, retraining=False,
        checkpoint_sha256=digest_file(args.checkpoint),
        feature_replacement="categorical training distribution" if args.task == "graph"
                            else "empirical rows from training contexts"))
