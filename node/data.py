"""Read existing Node inputs and splits without downloads or resampling."""

from collections import Counter, OrderedDict
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zlib

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph


def _digest(split):
    return hashlib.sha256(json.dumps(split, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True).encode()).hexdigest()


def _read_split(split_file, num_nodes):
    payload = json.loads(Path(split_file).read_text(encoding='utf-8-sig'))
    source = payload.get('split', payload)
    split = {key: source[key] for key in ('train', 'test', 'unused')}
    groups = []
    for key, values in split.items():
        if not isinstance(values, list) or any(type(n) is not int for n in values):
            raise ValueError('Split ' + key + ' must be an ordered integer list')
        if any(n < 0 or n >= num_nodes for n in values):
            raise ValueError('Split target is outside the original graph')
        group = set(values)
        if len(group) != len(values):
            raise ValueError('Duplicate targets in split ' + key)
        if any(group & other for other in groups):
            raise ValueError('Overlapping train, test or unused targets')
        groups.append(group)
    if len(set.union(*groups)) != num_nodes:
        raise ValueError('Split must partition the original graph targets')
    if not split['train'] or not split['test']:
        raise ValueError('Training and test targets must be nonempty')
    return split


def _validate_labels(data, split, shots):
    if type(shots) is not int or shots < 1:
        raise ValueError('Shots must be a positive integer')
    labels = data.y.view(-1).tolist()
    if len(labels) != data.num_nodes:
        raise ValueError('Expected one original label per node')
    if any(type(label) is not int or label < 0 for label in labels):
        raise ValueError('Expected nonnegative integer class labels; labels are never remapped')
    categories = set(labels)
    counts = Counter(labels[node] for node in split['train'])
    if set(counts) != categories or any(counts[label] != shots for label in categories):
        raise ValueError('Training targets do not match the requested shots per class')
    return max(labels) + 1


def _processed_file(data_root, dataset):
    root = Path(data_root).expanduser()
    if root.is_file():
        return root
    if dataset in ('Cora', 'CiteSeer', 'PubMed'):
        relative = Path('Planetoid') / dataset / 'processed' / 'data.pt'
    elif dataset == 'ogbn-arxiv':
        relative = Path('ogb') / 'ogbn_arxiv' / 'processed' / 'geometric_data_processed.pt'
    elif dataset == 'Flickr':
        relative = Path('Flickr') / 'processed' / 'data.pt'
    else:
        relative = Path(dataset) / 'processed' / 'data.pt'
    for candidate in (root / 'data' / relative, root / relative,
                      root / 'data.pt', root / 'geometric_data_processed.pt'):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Existing processed input not found: ' + str(root / 'data' / relative))


def extract_record(data, node):
    subset, edges, mapping, _ = k_hop_subgraph(node_idx=int(node), num_hops=2,
                        edge_index=data.edge_index, relabel_nodes=True)
    return dict(subset=subset, edge_index=edges, target_node=int(mapping.item()), node=int(node))


class RecordStore:
    """Read-only SQLite records with a bounded decompressed-tensor LRU."""

    def __init__(self, path, lru_bytes=256 * 1024 * 1024):
        self.path = Path(path).resolve(strict=True)
        self.lru_bytes = int(lru_bytes)
        if self.lru_bytes < 0:
            raise ValueError('Cache size must be nonnegative')
        self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro&immutable=1', uri=True)
        self.cached = OrderedDict()
        self.cached_bytes = 0

    def get(self, node):
        node = int(node)
        if node in self.cached:
            record, size = self.cached.pop(node)
            self.cached[node] = record, size
            return record
        row = self.connection.execute('SELECT payload FROM records WHERE node=?', (node,)).fetchone()
        if row is None:
            raise KeyError('Missing cached target: ' + str(node))
        record = torch.load(io.BytesIO(zlib.decompress(row[0])), map_location='cpu', weights_only=True)
        size = sum(value.numel() * value.element_size() for value in record.values()
                   if isinstance(value, torch.Tensor))
        if size <= self.lru_bytes:
            while self.cached and self.cached_bytes + size > self.lru_bytes:
                _, (_, old_size) = self.cached.popitem(last=False)
                self.cached_bytes -= old_size
            self.cached[node] = record, size
            self.cached_bytes += size
        return record

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.cached.clear()
        self.cached_bytes = 0


class DictionaryStore:
    def __init__(self, records):
        self.records = records

    def get(self, node):
        return self.records[int(node)]

    def close(self):
        pass


class Subgraphs(Dataset):
    def __init__(self, data, records, store=None):
        self.data, self.records, self.store = data, records, store

    def __len__(self):
        return len(self.records)

    def record(self, index):
        entry = self.records[index]
        if isinstance(entry, dict):
            record, node = entry, int(entry['node'])
        else:
            node = int(entry)
            record = self.store.get(node) if self.store else extract_record(self.data, node)
        subset, edges = record['subset'], record['edge_index']
        center = int(record['target_node'])
        if int(record['node']) != node or subset.dtype != torch.long or subset.dim() != 1:
            raise ValueError('Invalid topology record or target order')
        if not 0 <= center < subset.numel() or int(subset[center]) != node:
            raise ValueError('Cached center does not map to its original target')
        if bool(((subset < 0) | (subset >= self.data.num_nodes)).any()):
            raise ValueError('Cached subset is outside the original graph')
        if edges.dtype != torch.long or edges.dim() != 2 or edges.size(0) != 2:
            raise ValueError('Expected an int64 COO edge_index')
        if bool(((edges < 0) | (edges >= subset.numel())).any()):
            raise ValueError('Cached edges are not locally relabelled')
        return record

    def __getitem__(self, index):
        record = self.record(index)
        return Data(x=self.data.x[record['subset']], edge_index=record['edge_index'],
                    y=self.data.y[record['node']].view(1), target_node=record['target_node'])

    def close(self):
        if self.store is not None:
            self.store.close()


def _record_store_path(name, cache_file):
    path = Path(name).expanduser()
    if path.is_absolute():
        return path.resolve(strict=True)
    for parent in cache_file.resolve().parents:
        candidate = parent / path
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError('External record store not found: ' + str(name))


def _cache_store(cache, split, shots):
    path = Path(cache).expanduser().resolve(strict=True)
    if path.suffix in ('.sqlite', '.db'):
        return RecordStore(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError('Expected a topology-cache mapping')
    hashes = payload.get('split_sha256_by_shots', {})
    expected = hashes.get(str(shots), payload.get('split_sha256'))
    if expected is not None and expected != _digest(split):
        raise ValueError('Topology-cache split hash differs from the supplied split')
    info = payload.get('record_store')
    if info is not None:
        return RecordStore(_record_store_path(info['path'], path),
                           info.get('lru_bytes', 256 * 1024 * 1024))
    records = payload.get('records', payload)
    if isinstance(records, dict) and 'train' in records:
        records = [record for part in ('train', 'test') for record in records[part]]
    elif isinstance(records, dict):
        records = list(records.values())
    if not isinstance(records, (list, tuple)) or any(not isinstance(r, dict) for r in records):
        raise ValueError('Cache must contain explicit records or a record_store reference')
    mapping = {}
    for record in records:
        node = int(record['node'])
        if node in mapping:
            raise ValueError('Duplicate cached topology target: ' + str(node))
        mapping[node] = record
    required = set(split['train']) | set(split['test'])
    if not required <= mapping.keys():
        raise ValueError('Cache does not cover all supplied train and test targets')
    return DictionaryStore(mapping)


def load(data_root, dataset, split_file, shots, cache=None):
    """Load trusted external .pt inputs; never process, download or generate splits.

    The returned split contains only ordered train/test/unused lists. A cache
    may be an original .pt payload or its immutable topology.sqlite database.
    Without a cache, records are extracted on access with the original PyG call.
    """
    processed = _processed_file(data_root, dataset)
    payload = torch.load(processed, map_location='cpu', weights_only=False)
    graph = payload[0] if isinstance(payload, (tuple, list)) else payload
    if isinstance(graph, dict):
        graph = Data.from_dict(graph)
    if not isinstance(graph, Data) or graph.x is None or graph.y is None or graph.edge_index is None:
        raise ValueError('Expected a processed homogeneous graph with x, y and edge_index')
    if graph.x.dim() != 2 or graph.x.size(0) != graph.num_nodes:
        raise ValueError('Expected one unchanged feature row per original node')
    split = _read_split(split_file, graph.num_nodes)
    classes = _validate_labels(graph, split, shots)
    store = _cache_store(cache, split, shots) if cache is not None else None
    train = Subgraphs(graph, split['train'], store)
    test = Subgraphs(graph, split['test'], store)
    return train, test, graph.x.size(1), classes, split
