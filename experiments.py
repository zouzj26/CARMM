"""Entry points shared by the graph and node experiments."""

import argparse
import importlib
from pathlib import Path

from utils import PRETRAINS, configuration


def parser(task, experiment):
    p = argparse.ArgumentParser(description="CARMM " + task + " " + experiment.replace("_", " "))
    p.add_argument("--dataset", required=True)
    p.add_argument("--pretrain", required=True, choices=list(PRETRAINS))
    p.add_argument("--seed", type=int, choices=range(5), default=0)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", type=Path, help="Override the prepared paper split with an ordered split JSON")
    p.add_argument("--pretrained", type=Path, help="Pre-trained backbone state dictionary")
    p.add_argument("--cache", type=Path, help="Existing node topology cache, if used")
    p.add_argument("--config", type=Path, help="Explicit configuration JSON")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    if experiment == "label_budget":
        p.add_argument("--shots", type=int, required=True,
                       choices=[5, 10, 20, 50] if task == "graph" else [1, 5, 10, 20])
    else:
        p.set_defaults(shots=50 if task == "graph" else 5)
    if experiment == "ablation":
        p.add_argument("--variant", choices=["neither", "camp_only", "pcmm_only", "full"], required=True)
    else:
        p.set_defaults(variant="full")
    if experiment == "corruption":
        p.add_argument("--checkpoint", type=Path, required=True, help="Unchanged clean peak checkpoint")
        protocol = importlib.import_module(task + ".corruption.protocol")
        p.add_argument("--family", choices=["all", *protocol.CORRUPTION_LEVELS], default="all")
        p.add_argument("--base-seed", type=int, default=20260915,
                       help="Base seed for graph corruptions. Node draws use the split seed and target node.")
        p.add_argument("--replicas", type=int, default=5)
    return p


def run(task, experiment):
    p = parser(task, experiment)
    args = p.parse_args()
    if experiment == "corruption" and args.replicas < 1:
        p.error("--replicas must be at least 1.")
    args.task, args.experiment = task, experiment
    if args.split is None:
        args.split = args.data_root / "splits" / args.dataset / f"seed{args.seed}" / f"{args.shots}.json"
        if not args.split.is_file():
            p.error(f"Paper split missing: {args.split}. Run python prepare_data.py --dataset {args.dataset} "
                    f'--data-root "{args.data_root}" --with-encoders, or provide --split for a custom setting.')
    args.pretrain = PRETRAINS[args.pretrain]
    args.config = configuration(task, args.dataset, args.pretrain, args.config)
    if args.config["epochs"] != 200:
        p.error("The paper protocol uses 200 training epochs.")
    if not args.pretrained:
        suffix = "GIN_5" if task == "graph" else "GCN_0"
        args.pretrained = args.data_root / "pretrained_gnns" / (
            args.dataset + "_" + args.pretrain + "_" + suffix + ".pth")
    if not args.split.is_file():
        p.error(f"Split file missing: {args.split}")
    if not args.pretrained.is_file():
        p.error(f"Encoder checkpoint missing: {args.pretrained}. Run python prepare_data.py "
                f'--dataset {args.dataset} --data-root "{args.data_root}" --with-encoders '
                "to prepare the paper checkpoints, or pass --pretrained with an existing file.")
    args.data_module = importlib.import_module(task + ".data")
    args.model_module = importlib.import_module(task + ".model")
    if experiment == "corruption":
        from perturbation import evaluate_corruptions
        evaluate_corruptions(args)
    elif experiment == "parameter":
        from benchmark import measure
        measure(args)
    else:
        from training import train
        train(args)
