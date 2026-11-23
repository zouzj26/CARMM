"""Downstream adaptation with the frozen encoder outside the optimizer."""

import csv
from pathlib import Path
import time

import torch
from torch_geometric.loader import DataLoader

from utils import digest_file, digest_json, parameter_hash, set_seed, write_json


class LegacySampler(torch.utils.data.Sampler):
    def __init__(self, data, generator):
        self.data, self.generator = data, generator

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        seed = int(torch.empty((), dtype=torch.int64).random_(generator=self.generator).item())
        generator = torch.Generator().manual_seed(seed)
        yield from torch.randperm(len(self.data), generator=generator).tolist()
        torch.randperm(len(self.data), generator=generator)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        batch = batch.to(device)
        target = batch.y.view(-1)
        prediction = model(batch).argmax(1)
        correct += int((prediction == target).sum().item())
        total += target.numel()
    if total == 0:
        raise ValueError("The test split is empty.")
    return 100.0 * correct / total


def train(args):
    config = args.config
    set_seed(args.seed, config.get("torch_threads", 1))
    train_data, test_data, width, classes, split = args.data_module.load(
        args.data_root, args.dataset, args.split, args.shots, cache=args.cache)
    set_seed(args.seed, config.get("torch_threads", 1))
    device = torch.device(args.device)
    model = args.model_module.build(width, classes, config, variant=args.variant,
                                    pretrained=args.pretrained, device=device)
    parameters = list(model.adaptation_parameters())
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    if encoder_ids & {id(p) for p in parameters}:
        raise RuntimeError("Encoder parameters must not enter the optimizer.")
    optimizer = torch.optim.Adam(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().set_state(torch.get_rng_state())
    train_loader = DataLoader(train_data, batch_size=config["batch_size"],
                              sampler=LegacySampler(train_data, generator), generator=generator,
                              num_workers=0)
    test_loader = DataLoader(test_data, batch_size=config["batch_size"], shuffle=False,
                             generator=generator, num_workers=0)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    before = parameter_hash(model.encoder)
    best, peak_epoch = -1.0, None
    start = time.perf_counter()
    fields = ["epoch", "train_loss", "test_accuracy_percent", "peak_test_accuracy_percent", "epoch_seconds"]
    with (output / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, 201):
            begin = time.perf_counter()
            model.train()
            losses = []
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(batch), batch.y.view(-1))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite downstream loss.")
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            accuracy = evaluate(model, test_loader, device)
            if accuracy > best:
                best, peak_epoch = accuracy, epoch
                torch.save(dict(model=model.state_dict(), config=config, task=args.task,
                                dataset=args.dataset, pretrain=args.pretrain, shots=args.shots,
                                variant=args.variant, seed=args.seed, epoch=epoch,
                                accuracy_percent=accuracy, split_sha256=digest_json(split)),
                           output / "checkpoint.pt")
            row = dict(epoch=epoch, train_loss=sum(losses) / len(losses),
                       test_accuracy_percent=accuracy, peak_test_accuracy_percent=best,
                       epoch_seconds=time.perf_counter() - begin)
            writer.writerow(row)
            stream.flush()
            print("epoch={:03d} test={:.4f} peak={:.4f}".format(epoch, accuracy, best), flush=True)
    if parameter_hash(model.encoder) != before:
        raise RuntimeError("The encoder parameters changed during adaptation.")
    saved = torch.load(output / "checkpoint.pt", map_location=device, weights_only=True)
    model.load_checkpoint(saved)
    replay = evaluate(model, test_loader, device)
    if replay != best:
        raise RuntimeError("The peak checkpoint did not reproduce its recorded accuracy.")
    write_json(output / "result.json", dict(task=args.task, dataset=args.dataset,
        pretrain=args.pretrain, shots=args.shots, variant=args.variant, seed=args.seed,
        config=config, metric="PeakTest@200", epochs_completed=200,
        peak_test_accuracy_percent=best, peak_epoch=peak_epoch, checkpoint_replay_passed=True,
        encoder_parameters_unchanged=True, split_sha256=digest_json(split),
        pretrained_sha256=digest_file(args.pretrained), elapsed_seconds=time.perf_counter() - start))
