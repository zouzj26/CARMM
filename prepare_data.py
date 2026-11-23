"""Prepare the public datasets and install the ordered splits used in CARMM."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

from utils import digest_file


ASSETS = Path(__file__).resolve().parent / "paper_inputs"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))


def download(url, path):
    print("Downloading", url.rsplit("/", 1)[-1], flush=True)
    request = Request(url, headers={"User-Agent": "CARMM-data/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=120) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
                length = response.headers.get("Content-Length")
                if length is not None and output.tell() != int(length):
                    raise HTTPException("Incomplete download")
            return
        except (URLError, HTTPException, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def unpack_raw(url, root, members):
    archive = root / "source.zip"
    download(url, archive)
    with zipfile.ZipFile(archive) as source:
        for name, target in members.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            matches = [item for item in source.namelist() if item == name or item.endswith("/" + name)]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} in {url}")
            with source.open(matches[0]) as stream, target.open("wb") as output:
                shutil.copyfileobj(stream, output, length=1024 * 1024)


def prepare_encoders(dataset, root):
    checksums = json.loads((ASSETS / "encoders.json").read_text(encoding="utf-8"))[dataset]
    task = MANIFEST[dataset]["task"]
    bundled_directory = ASSETS.parent / (task + "-inputs") / "pretrained_gnns"
    directory = root / "pretrained_gnns"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        pending = []
        for name, expected in checksums.items():
            target = directory / name
            if target.exists():
                if digest_file(target) != expected:
                    raise ValueError(f"Existing encoder differs from the paper checkpoint: {target}")
                continue
            bundled = bundled_directory / name
            if not bundled.is_file():
                raise FileNotFoundError(f"Bundled encoder missing: {bundled}. Restore this file from the repository.")
            staged = Path(temporary) / name
            shutil.copyfile(bundled, staged)
            if digest_file(staged) != expected:
                raise ValueError(f"Bundled encoder failed the checksum: {bundled}")
            pending.append((staged, target))
        for staged, target in pending:
            os.replace(staged, target)
    print(f"{dataset}: verified {len(checksums)} pretrained encoders in {directory}")


def preprocess(dataset, entry, root):
    from torch_geometric.datasets import Flickr, Planetoid, TUDataset

    data = root / "data"
    if entry["task"] == "graph":
        raw = data / "TUDataset" / dataset / "raw"
        unpack_raw("https://www.chrsmrrs.com/graphkerneldatasets/" + dataset + ".zip", root,
                   {dataset + "/" + name: raw / name for name in entry["raw_files"]})
        TUDataset(str(data / "TUDataset"), dataset, use_node_attr=False, use_edge_attr=False)
    elif dataset == "Flickr":
        raw = data / "Flickr" / "raw"
        names = ("adj_full.npz", "feats.npy", "class_map.json", "role.json")
        members = {name: raw / name for name in names}
        try:
            unpack_raw("https://dgl-data.s3-us-west-2.amazonaws.com/dataset/flickr.zip", root, members)
        except (URLError, HTTPException, TimeoutError, ConnectionError):
            unpack_raw("https://data.dgl.ai/dataset/flickr.zip", root, members)
        Flickr(str(raw.parent))
    elif dataset == "ogbn-arxiv":
        from ogb.nodeproppred import PygNodePropPredDataset

        folder = data / "ogb" / "ogbn_arxiv"
        names = ("edge", "node-feat", "node-label", "node_year", "num-edge-list", "num-node-list")
        members = {"arxiv/raw/" + key + ".csv.gz": folder / "raw" / (key + ".csv.gz")
                   for key in names}
        members["arxiv/RELEASE_v1.txt"] = folder / "RELEASE_v1.txt"
        unpack_raw("https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip", root, members)
        PygNodePropPredDataset(name=dataset, root=str(data / "ogb"))
    else:
        raw = data / "Planetoid" / dataset / "raw"
        raw.mkdir(parents=True)
        base = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/"
        for name, expected in entry["raw_sha256"].items():
            path = raw / name
            download(base + name, path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Unexpected contents of " + name)
        Planetoid(str(data / "Planetoid"), dataset)
    return root / entry["processed"]


def read_input(path, task, dataset):
    import torch
    from torch_geometric.data import Data

    if task == "graph":
        from graph.data import _CachedTUDataset

        graphs = _CachedTUDataset(str(path.parents[2]), name=dataset,
                                  use_node_attr=False, use_edge_attr=False)
        return graphs._data, graphs.slices
    payload = torch.load(path, map_location="cpu", weights_only=False)
    graph = payload[0] if isinstance(payload, (tuple, list)) else payload
    return (Data.from_dict(graph) if isinstance(graph, dict) else graph), {}


def input_digest(graph, slices):
    """Fingerprint the ordered tensors and graph boundaries used by the loaders."""
    digest = hashlib.sha256()
    for name in ("x", "edge_index", "edge_attr", "y"):
        for field, tensor in ((name, getattr(graph, name, None)),
                              ("slice:" + name, slices.get(name))):
            if tensor is None:
                continue
            array = tensor.detach().cpu().contiguous().numpy()
            header = json.dumps([field, array.dtype.str, list(array.shape)], separators=(",", ":"))
            digest.update(header.encode("ascii") + b"\n")
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def prepare(dataset, root):
    entry = MANIFEST[dataset]
    root.mkdir(parents=True, exist_ok=True)
    target = root / entry["processed"]
    with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-") as temporary:
        stage = Path(temporary)
        processed = target if target.is_file() else preprocess(dataset, entry, stage)
        graph, slices = read_input(processed, entry["task"], dataset)
        if input_digest(graph, slices) != entry["input_sha256"]:
            raise ValueError("Processed input differs from the paper for " + dataset +
                             ". Check the dataset version and the dependencies in README.md.")

        pending = []
        with zipfile.ZipFile(ASSETS / "splits.zip") as archive:
            for name, expected in entry["splits"].items():
                relative = Path("splits") / dataset / name
                output = root / relative
                contents = archive.read(dataset + "/" + name)
                if hashlib.sha256(contents).hexdigest() != expected:
                    raise ValueError("Bundled split checksum mismatch: " + str(relative))
                if output.is_file():
                    current = json.loads(output.read_text(encoding="utf-8-sig"))
                    if current != json.loads(contents):
                        raise ValueError("A different split already exists: " + str(output))
                else:
                    staged = stage / relative
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    staged.write_bytes(contents)
                    pending.append((staged, output))
        if processed != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(processed, target)
        for staged, output in pending:
            output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, output)
    print(f"{dataset}: verified inputs and {len(entry['splits'])} fixed splits in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", choices=sorted(MANIFEST))
    selection.add_argument("--all", action="store_true", help="Prepare all ten datasets")
    parser.add_argument("--data-root", type=Path, help="Input directory for a single dataset")
    parser.add_argument("--with-encoders", action="store_true",
                        help="Verify the four bundled encoders per dataset and copy them to a custom data root if needed")
    args = parser.parse_args()
    if args.all and args.data_root:
        parser.error("Use --data-root with a single --dataset.")
    for dataset in sorted(MANIFEST) if args.all else [args.dataset]:
        root = args.data_root or Path(MANIFEST[dataset]["task"] + "-inputs")
        prepare(dataset, root)
        if args.with_encoders:
            prepare_encoders(dataset, root)


if __name__ == "__main__":
    main()
