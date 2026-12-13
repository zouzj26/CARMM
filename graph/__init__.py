"""Graph classification adapters and configuration loading for CARMM."""

import copy
import json
from pathlib import Path


def _merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(dataset, pretrain, path=None):
    """Merge defaults, dataset settings, then Dataset/pretrain overrides."""
    path = Path(path) if path is not None else Path(__file__).with_name("config.json")
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if dataset not in document["datasets"]:
        raise ValueError("Unsupported graph dataset: " + str(dataset))
    supported = document.get("metadata", {}).get("pretrains", [])
    if supported and pretrain not in supported:
        raise ValueError("Unsupported graph pretraining strategy: " + str(pretrain))
    config = _merge(document["defaults"], document["datasets"][dataset])
    return _merge(config, document.get("overrides", {}).get(dataset + "/" + pretrain, {}))
