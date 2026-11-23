"""Parameter counts and isolated CUDA cost measurements."""

import csv
import gc
import os
from pathlib import Path
import subprocess
import time

import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from utils import parameter_hash, set_seed, write_json


def synchronize(device):
    torch.cuda.synchronize(device)


def active_processes():
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(command, text=True).strip().splitlines()
    return [(line.split(",")[0].strip(), int(line.split(",")[1].strip())) for line in lines if line.strip()]


def gpu_uuid(device):
    allocation = torch.empty(1, device=device)
    synchronize(device)
    properties = torch.cuda.get_device_properties(device)
    value = getattr(properties, "uuid", None)
    if value is not None:
        return str(value)
    owned = {uuid for uuid, pid in active_processes() if pid == os.getpid()}
    if len(owned) != 1:
        raise RuntimeError("Select one visible GPU for each cost-measurement process.")
    return owned.pop()


def require_exclusive(uuid):
    other = [pid for value, pid in active_processes() if value == uuid and pid != os.getpid()]
    if other:
        raise RuntimeError("Another compute process is using the measurement GPU: " + str(other))


def windows(total, size):
    if total < size:
        raise ValueError("The test split has fewer real inputs than the inference batch size.")
    return [list(range(round(i * (total - size) / 7), round(i * (total - size) / 7) + size))
            for i in range(8)]


def collate(dataset, indices):
    return Batch.from_data_list([dataset[i] for i in indices])


def inference(model, data, classes, device, uuid):
    model.eval()
    model.zero_grad(set_to_none=True)
    rows = []
    with torch.no_grad():
        for size in [1, 8, 16, 32, 64]:
            indices_per_window = windows(len(data), size)
            for repeat in range(3):
                require_exclusive(uuid)
                samples = []
                for indices in indices_per_window:
                    gc.collect()
                    torch.cuda.empty_cache()
                    batch = collate(data, indices).to(device)
                    for _ in range(5):
                        output = model(batch)
                    del output
                    synchronize(device)
                    baseline = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(20):
                        output = model(batch)
                    end.record()
                    end.synchronize()
                    cuda_ms = start.elapsed_time(end) / 20
                    if output.shape != (size, classes) or not bool(torch.isfinite(output).all()):
                        raise RuntimeError("Invalid inference output.")
                    allocated = torch.cuda.max_memory_allocated(device)
                    reserved = torch.cuda.max_memory_reserved(device)
                    del batch, output
                    synchronize(device)
                    begin = time.perf_counter()
                    for _ in range(5):
                        batch = collate(data, indices).to(device)
                        output = model(batch)
                        synchronize(device)
                    end_to_end_ms = 1000 * (time.perf_counter() - begin) / 5
                    samples.append(dict(indices=indices, cuda_ms=cuda_ms, end_to_end_ms=end_to_end_ms,
                                        peak_allocated_mib=allocated / 2**20,
                                        peak_reserved_mib=reserved / 2**20,
                                        incremental_mib=(allocated - baseline) / 2**20))
                    del batch, output
                cuda_mean = sum(s["cuda_ms"] for s in samples) / len(samples)
                rows.append(dict(batch_size=size, repeat=repeat, samples=samples,
                                 cuda_ms_per_batch=cuda_mean,
                                 end_to_end_ms_per_batch=sum(s["end_to_end_ms"] for s in samples) / len(samples),
                                 inputs_per_second=1000 * size / cuda_mean))
    return rows


def measure(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Cost measurements require an exclusively allocated CUDA GPU.")
    torch.cuda.set_device(device)
    uuid = gpu_uuid(device)
    require_exclusive(uuid)
    config = args.config
    set_seed(args.seed, 1, efficiency=True)
    train, test, width, classes, split = args.data_module.load(
        args.data_root, args.dataset, args.split, args.shots, cache=args.cache)
    model = args.model_module.build(width, classes, config, variant="full",
                                    pretrained=args.pretrained, device=device)
    parameters = list(model.adaptation_parameters())
    optimizer = torch.optim.Adam(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    if {id(p) for p in parameters} & {id(p) for p in model.encoder.parameters()}:
        raise RuntimeError("The measurement optimizer includes encoder parameters.")
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.encoder.parameters())
    head = sum(p.numel() for p in model.classifier.parameters())
    prompt = sum(p.numel() for p in model.prompt.parameters() if p.requires_grad)
    adapted = sum(p.numel() for p in parameters)
    counts = dict(backbone_parameters=backbone, head_parameters=head,
                  adapted_parameters=adapted, total_parameters=total,
                  prompt_parameters=prompt, alpha_parameters=adapted - head - prompt)
    generator = torch.Generator().manual_seed(args.seed + 20261025)
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        generator=generator, num_workers=0)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    before = parameter_hash(model.encoder)
    rows = []
    with (output / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "train_seconds", "device_present_seconds", "loss",
                  "peak_allocated_mib", "peak_reserved_mib"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, 201):
            require_exclusive(uuid)
            model.train()
            torch.cuda.reset_peak_memory_stats(device)
            synchronize(device)
            begin = time.perf_counter()
            step_seconds, loss_total, examples = 0.0, 0.0, 0
            for batch in loader:
                batch = batch.to(device)
                synchronize(device)
                step = time.perf_counter()
                model.zero_grad(set_to_none=True)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(batch), batch.y.view(-1))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite benchmark loss.")
                loss.backward()
                optimizer.step()
                synchronize(device)
                step_seconds += time.perf_counter() - step
                loss_total += float(loss.detach()) * batch.num_graphs
                examples += batch.num_graphs
                del batch, loss
            synchronize(device)
            row = dict(epoch=epoch, train_seconds=time.perf_counter() - begin,
                       device_present_seconds=step_seconds, loss=loss_total / examples,
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            rows.append(row)
            writer.writerow(row)
            stream.flush()
    if parameter_hash(model.encoder) != before:
        raise RuntimeError("Encoder parameters changed during the cost experiment.")
    torch.save(dict(model=model.state_dict(), config=config, epoch=200,
                    scope="cost_only_no_accuracy_selection"), output / "checkpoint.pt")
    measurements = inference(model, test, classes, device, uuid)
    write_json(output / "inference.json", measurements)
    write_json(output / "result.json", dict(task=args.task, dataset=args.dataset,
        pretrain=args.pretrain, shots=args.shots, seed=args.seed, config=config,
        epochs_completed=200, counts=counts, gpu_uuid=uuid,
        gpu_name=torch.cuda.get_device_name(device), fp32=True, tf32=False,
        accuracy_evaluated=False, encoder_parameters_unchanged=True,
        train_seconds_per_epoch=sum(r["train_seconds"] for r in rows) / 200,
        peak_training_memory_mib=max(r["peak_allocated_mib"] for r in rows)))
