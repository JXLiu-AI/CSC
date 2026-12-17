"""Reference split, class prompts and batch order. No implicit downloads."""

import gzip
import hashlib
import json

import torch

from .dependencies import ROOT


def restore_sun_order(dataset, expected):
    with gzip.open(ROOT / "configs/sun-order.json.gz", "rt") as source:
        order = json.load(source)
    entries = sorted(
        zip(dataset._image_files, dataset._labels, strict=True),
        key=lambda item: item[0].relative_to(dataset._data_dir).as_posix(),
    )
    ordered = [entries[i] for i in order]
    names = [p.relative_to(dataset._data_dir).as_posix() for p, _ in ordered]
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != expected:
        raise ValueError("SUN397 file list differs from the full reference release")
    dataset._image_files = [p for p, _ in ordered]
    dataset._labels = [label for _, label in ordered]


def prepare(backend, args, name):
    u = backend.utils
    specs = {
        "cifar10": (u.CIFAR10, dict(train=False)),
        "STL10": (u.STL10, dict(split="test")),
        "Caltech101": (u.caltech.Caltech101, dict(target_type="category")),
        "Caltech256": (u.caltech.Caltech256, {}),
        "oxfordpet": (u.oxford_iiit_pet.OxfordIIITPet, dict(split="test")),
        "Food101": (u.food101.Food101, dict(split="test")),
        "Country211": (u.country211.Country211, dict(split="test")),
        "dtd": (u.dtd.DTD, dict(split="test")),
        "flowers102": (u.flowers102.Flowers102, dict(split="test")),
        "SUN397": (u.sun397.SUN397, {}),
        "fgvc_aircraft": (u.fgvc_aircraft.FGVCAircraft, dict(split="test")),
    }
    if name == "ImageNet":
        dataset, loader = u.load_val_dataset(args, name)
    else:
        cls, options = specs[name]
        transform = (
            u.preprocess224_caltech if name.startswith("Caltech") else u.preprocess224
        )
        dataset = cls(args.root, transform=transform, download=False, **options)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            shuffle=False,
        )
    expected = json.loads((ROOT / "configs/splits.json").read_text())[name]
    if len(dataset) != expected["count"]:
        raise ValueError(
            f"{name}: found {len(dataset)} images; expected {expected['count']}"
        )
    if name == "SUN397":
        restore_sun_order(dataset, expected["file_order_sha256"])
    texts = u.get_text_prompts_val([dataset], [name])[0]
    tokens = backend.clip.tokenize(texts)
    if (
        len(texts) != expected["classes"]
        or hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
        != expected["prompts_sha256"]
    ):
        raise ValueError(f"{name}: class count, prompt text or class order differs")
    return dataset, loader, tokens
