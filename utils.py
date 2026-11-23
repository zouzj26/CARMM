"""Configuration, random streams and result serialization."""

import hashlib
import json
from pathlib import Path
import random
import statistics


PRETRAINS = {
    "GraphCL": "GraphCL",
    "SimGRACE": "SimGRACE",
    "EP-GPPT": "EdgePredGPPT",
    "EP-GraphPrompt": "EdgePredGraphPrompt",
    "EdgePredGPPT": "EdgePredGPPT",
    "EdgePredGraphPrompt": "EdgePredGraphPrompt",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode()).hexdigest()


def seed_for(*parts):
    value = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**63 - 1)


def merge(base, updates):
    output = dict(base)
    for key, value in updates.items():
        output[key] = merge(output.get(key, {}), value) if isinstance(value, dict) else value
    return output


def configuration(task, dataset, pretrain, path=None):
    source = Path(path) if path else Path(__file__).parent / task / "config.json"
    document = read_json(source)
    if "defaults" not in document:
        return document
    if dataset not in document["datasets"]:
        raise ValueError("Unknown dataset: " + dataset)
    config = merge(document["defaults"], document["datasets"][dataset])
    return merge(config, document.get("overrides", {}).get(dataset + "/" + pretrain, {}))


def set_seed(seed, threads=1, efficiency=False):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = not efficiency
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = not efficiency


def parameter_hash(module):
    h = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        array = parameter.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def summarize(paths):
    rows = [read_json(path) for path in paths]
    if len(rows) != 5 or sorted(row["seed"] for row in rows) != list(range(5)):
        raise ValueError("Supply one completed result for each seed 0 through 4.")
    keys = ("task", "dataset", "pretrain", "shots", "variant", "config")
    if any(any(row[key] != rows[0][key] for key in keys) for row in rows):
        raise ValueError("Results belong to different experiment configurations.")
    if any(row.get("metric") != "PeakTest@200" or row.get("epochs_completed") != 200
           for row in rows):
        raise ValueError("Only completed PeakTest@200 runs can be summarized.")
    values = [row["peak_test_accuracy_percent"] for row in rows]
    return dict(mean=statistics.mean(values), std=statistics.pstdev(values), ddof=0,
                seeds=[row["seed"] for row in rows], values=values)
