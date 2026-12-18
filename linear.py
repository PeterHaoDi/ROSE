# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from DINOv3 for ROSE under the DINOv3 License Agreement.
"""Train or apply a linear classifier on frozen ROSE features."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from backbone import load_backbone


def gaussian_crop(image):
    """ROSE training crop with Gaussian offsets around the image center."""

    def offset(space):
        pos = int(torch.normal(0.5 * space, 0.3 * space, size=(1,)).item())
        return max(0, min(pos, space))

    width, height = image.size
    bounds = torch.log(torch.tensor([3 / 4, 4 / 3]))
    for _ in range(10):
        area = width * height * torch.empty(1).uniform_(0.32, 1).item()
        ratio = torch.empty(1).uniform_(*bounds).exp().item()
        w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
        if 0 < w <= width and 0 < h <= height:
            top, left = offset(height - h), offset(width - w)
            break
    else:
        w, h = min(width, round(height * 4 / 3)), min(height, round(width * 4 / 3))
        top, left = (height - h) // 2, (width - w) // 2
    return T.functional.resized_crop(image, top, left, h, w, (224, 224), T.InterpolationMode.BICUBIC)


def transform(train=False):
    ops = (
        [gaussian_crop, T.RandomHorizontalFlip()]
        if train
        else [T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(224)]
    )
    return T.Compose([*ops, T.ToTensor(), T.Normalize((0.688, 0.618, 0.596), (0.357, 0.237, 0.249))])


class HAM10K(Dataset):
    def __init__(self, samples, train=False):
        self.samples = samples
        self.transform = transform(train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def datasets(root):
    if (root / "train").is_dir():
        train = ImageFolder(root / "train", transform(True))
        val = ImageFolder(root / "val", transform())
        test = ImageFolder(root / "test", transform()) if (root / "test").is_dir() else None
        if any(ds.class_to_idx != train.class_to_idx for ds in (val, test) if ds is not None):
            raise ValueError("Use the same class directories in each split.")
        return train, val, test, train.classes

    # Original HAM10K CSV order and seeded 70/20/10 split.
    images = root / "ssl_data"
    meta = root / "HAM.csv" if (root / "HAM.csv").is_file() else images / "HAM.csv"
    with meta.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = [(r["dx"] or "").strip() for r in rows]
    if any(not label or label.lower() == "nan" for label in labels):
        raise ValueError("Each row in HAM.csv needs a dx label.")
    classes = sorted(set(labels))
    samples = []
    for i in np.random.RandomState(42).permutation(len(rows)):
        row = rows[i]
        name = row.get("image_id") or row.get("isic_id")
        if not name:
            raise ValueError("Each row in HAM.csv needs an image_id or isic_id.")
        samples.append((images / "HAM" / f"{name}.jpg", classes.index(labels[i])))
    a, b = int(0.7 * len(rows)), int(0.9 * len(rows))
    if len({target for _, target in samples[:a]}) != len(classes):
        raise ValueError("Some HAM.csv classes are absent from the training split.")
    return HAM10K(samples[:a], True), HAM10K(samples[a:b]), HAM10K(samples[b:]), classes


def features(model, images):
    device = model.cls_token.device
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        return model(images.to(device))


def batches(loader):
    while True:
        yield from loader


@torch.no_grad()
def accuracy(heads, model, loader):
    correct = torch.zeros(len(heads), device=model.cls_token.device)
    for images, target in loader:
        x = features(model, images)
        pred = torch.stack([head(x).argmax(1) for head in heads])
        correct += (pred == target.to(x.device)).sum(1)
    return (correct / len(loader.dataset)).tolist()


def train(args, model):
    training, val, test, classes = datasets(args.data)
    if len(classes) < 2 or not len(training) or not len(val):
        raise ValueError("Training requires at least two classes and nonempty train and val splits.")
    size = min(args.batch_size, len(training))
    stream = batches(DataLoader(training, size, shuffle=True, drop_last=True, num_workers=args.workers))
    validation = DataLoader(val, args.batch_size, num_workers=args.workers)
    # All learning rates share the same frozen features at each training step.
    rates = [lr * size / 256 for lr in args.lr]
    heads = [nn.Linear(model.feature_dim, len(classes)).to(model.cls_token.device) for _ in rates]
    for head in heads:
        nn.init.normal_(head.weight, std=0.01)
        nn.init.zeros_(head.bias)
    groups = [{"params": head.parameters(), "lr": lr} for head, lr in zip(heads, rates)]
    optimizer = torch.optim.SGD(groups, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * args.steps)
    args.head.parent.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(args.epochs):
        for _ in range(args.steps):
            images, target = next(stream)
            x = features(model, images)
            target = target.to(x.device)
            loss = sum(nn.functional.cross_entropy(head(x), target) for head in heads)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        scores = accuracy(heads, model, validation)
        idx = scores.index(max(scores))
        print(
            f"Epoch {epoch + 1}/{args.epochs}  val={scores[idx]:.2%}  initial_lr={rates[idx]:g}", flush=True
        )
        if scores[idx] >= best:
            best = scores[idx]
            torch.save({"classes": classes, "head": heads[idx].state_dict()}, args.head)
    print(f"Best validation accuracy {best:.2%}  saved to {args.head}")
    if test is not None:
        head = load_head(args, model)[0]
        loader = DataLoader(test, args.batch_size, num_workers=args.workers)
        print(f"Test accuracy {accuracy([head], model, loader)[0]:.2%}")


def load_head(args, model):
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    if "linear_classifiers" in checkpoint:
        # Original HAM10K checkpoints store a grid of heads without class names.
        if not args.ham_key:
            raise ValueError("Select the original HAM10K classifier with --ham-key (see README).")
        classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
        prefix = f"classifiers_dict.{args.ham_key}.linear."
        params = {k.removeprefix("module."): v for k, v in checkpoint["linear_classifiers"].items()}
        state = {k: params[prefix + k] for k in ("weight", "bias")}
    else:
        classes, state = checkpoint["classes"], checkpoint["head"]
    head = nn.Linear(model.feature_dim, len(classes))
    head.load_state_dict(state)
    return head.to(model.cls_token.device).eval(), classes


@torch.no_grad()
def predict(args, model):
    head, classes = load_head(args, model)
    preprocess = transform()
    for path in args.images:
        with Image.open(path) as image:
            x = preprocess(image.convert("RGB")).unsqueeze(0)
        scores = head(features(model, x)).softmax(1)[0].tolist()
        label = classes[scores.index(max(scores))]
        print(json.dumps({"image": str(path), "prediction": label, "scores": dict(zip(classes, scores))}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit and select a linear head")
    infer = commands.add_parser("predict", help="Predict one or more images")
    for cmd in (fit, infer):
        cmd.add_argument("--weights", type=Path, default=Path("weights/teacher_checkpoint.pth"))
        cmd.add_argument("--head", type=Path, default=Path("linear.pth"))
        cmd.add_argument(
            "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
        )
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--batch-size", type=int, default=128)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--epochs", type=int, default=80)
    fit.add_argument("--steps", type=int, default=20, help="Training batches per epoch")
    fit.add_argument(
        "--lr",
        type=float,
        nargs="+",
        default=[1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1],
        help="Base learning rates at batch size 256",
    )
    infer.add_argument("images", type=Path, nargs="+")
    infer.add_argument("--ham-key", help="Classifier name in an original HAM10K multi-head checkpoint")
    args = parser.parse_args()
    if args.command == "train":
        if min(args.batch_size, args.steps, args.epochs) < 1 or args.workers < 0:
            parser.error("Batch size, steps and epochs must be positive. Workers must be nonnegative.")
        if not all(math.isfinite(lr) and lr > 0 for lr in args.lr):
            parser.error("Learning rates must be finite and positive.")
    if args.head.resolve() == args.weights.resolve():
        parser.error("--head and --weights must point to separate files.")
    if not args.weights.is_file():
        parser.error(
            f"ROSE weights missing at {args.weights}. Supply --weights /path/to/teacher_checkpoint.pth"
        )
    if args.command == "predict" and not args.head.is_file():
        parser.error(f"Missing {args.head}. Train a classifier or supply --head /path/to/linear.pth")
    torch.manual_seed(0)
    model = load_backbone(args.weights, torch.device(args.device))
    if args.command == "train":
        train(args, model)
    else:
        predict(args, model)


if __name__ == "__main__":
    main()
