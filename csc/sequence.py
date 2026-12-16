"""Diagnostic: replay a historical multi-dataset launch without reseeding."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .dependencies import ROOT
from .evaluate import evaluate, initialize, load_backend


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=Path.home() / ".cache/clip/ViT-B-32.pt"
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        choices=json.loads((ROOT / "configs/splits.json").read_text()),
    )
    p.add_argument(
        "--limit-batches", type=int, help="Smoke test only; changes the RNG stream"
    )
    args = p.parse_args()
    if len(args.datasets) < 2 or len(set(args.datasets)) != len(args.datasets):
        p.error("specify at least two distinct datasets in the historical order")
    if args.limit_batches is not None and args.limit_batches < 1:
        p.error("limit must be positive")
    data = args.data.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = SimpleNamespace(**json.loads((ROOT / "configs/table1.json").read_text()))
    backend = load_backend()
    components = initialize(backend, cfg.seed, checkpoint)
    for name in args.datasets:
        run = SimpleNamespace(
            data=data,
            output=output / name,
            checkpoint=checkpoint,
            dataset=name,
            sequence=args.datasets,
            limit_batches=args.limit_batches,
        )
        run.output.mkdir()
        evaluate(run, cfg, backend, *components)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
