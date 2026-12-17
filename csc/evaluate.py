"""Evaluate the frozen ViT-B/32 protocol. A fresh invocation resets all RNGs."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
from tqdm import tqdm

from .config import REFERENCE_PATH, load_config
from .defense import CSC
from .dependencies import CLIP_SHA, REVISION, ROOT, TTC, digest, verify


def load_backend():
    verify()
    sys.path.insert(0, str(TTC / "code"))
    import attacks
    import func
    import utils
    from models.prompters import NullPrompter, TokenPrompter
    from replace import clip

    return SimpleNamespace(
        clip=clip,
        attacks=attacks,
        func=func,
        utils=utils,
        null=NullPrompter,
        token=TokenPrompter,
    )


def initialize(backend, seed, checkpoint):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if digest(checkpoint) != CLIP_SHA:
        raise ValueError("Wrong ViT-B/32 checkpoint SHA256")
    model, _ = backend.clip.load(str(checkpoint), "cuda", jit=False, prompt_len=0)
    model.requires_grad_(False)
    backend.utils.convert_models_to_fp32(model)
    model = torch.nn.DataParallel(model).eval()
    prompt = torch.nn.DataParallel(backend.null()).cuda().eval()
    token = torch.nn.DataParallel(backend.token(0)).cuda().eval()
    return model, prompt, token


def make_defense(backend, model, token, tokens, cfg):
    def encode(x):
        return model.module.encode_image(
            backend.func.clip_img_preprocessing(x), token()
        )

    def classify(x):
        return backend.func.multiGPU_CLIP(
            None,
            None,
            None,
            model,
            backend.func.clip_img_preprocessing(x),
            text_tokens=tokens,
            prompt_token=None,
        )[0]

    with torch.no_grad():
        texts = torch.nn.functional.normalize(
            model.module.encode_text(tokens).float(), dim=-1
        )
    return CSC(encode, classify, texts, cfg)


def perturb(backend, model, prompt, tokens, images, labels, cfg):
    eps = cfg.test_eps / 255.0
    if cfg.attack == "autoattack":
        return backend.attacks.attack_auto(
            model, images, labels, tokens, None, None, epsilon=eps
        )
    # The reference passes no prompt tokens to the classifier and uses no text cache.
    args = (
        None,
        prompt,
        model,
        None,
        None,
        lambda: None,
        torch.nn.CrossEntropyLoss(reduction="sum"),
        images,
        labels,
    )
    steps = (cfg.test_step_size / 255.0, cfg.test_steps, "l_inf")
    if cfg.attack == "pgd":
        delta = backend.attacks.attack_pgd(
            *args, *steps, text_tokens=tokens, epsilon=eps
        )
    elif cfg.attack == "CW":
        delta = backend.attacks.attack_CW(*args, tokens, *steps, epsilon=eps)
    else:
        raise ValueError(cfg.attack)
    return (images + delta).detach()


def write_new(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def evaluate(args, cfg, backend, model, prompt, token):
    paths = SimpleNamespace(
        root=str(args.data),
        imagenet_root=str(args.data / "ImageNet"),
        evaluate=True,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    # Upstream ImageNet prompt lookup is relative to its own project root.
    os.chdir(TTC)
    from .data import prepare

    dataset, loader, tokens = prepare(backend, paths, args.dataset)
    tokens = tokens.cuda()
    if cfg.shuffle:
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            pin_memory=True,
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=cfg.num_workers,
        )
    defense = make_defense(backend, model, token, tokens, cfg)
    record = dict(
        dataset=args.dataset,
        config=vars(cfg),
        expected=len(dataset),
        limit_batches=args.limit_batches,
        sequence=getattr(args, "sequence", None),
        ttc=REVISION,
        checkpoint_sha256=CLIP_SHA,
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0),
        torchvision=torchvision.__version__,
        numpy=np.__version__,
        prompts_sha256=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
        sources={f.name: digest(f) for f in sorted((ROOT / "csc").glob("*.py"))},
    )
    write_new(args.output / "manifest.json", record)
    totals = dict(clean_mv=0, clean=0, robust_mv=0, robust=0)
    seen = 0
    data_hash = hashlib.sha256()
    with (args.output / "batches.jsonl").open("x") as stream:
        for index, (images, labels) in enumerate(tqdm(loader)):
            for tensor in (images, labels):
                data_hash.update(tensor.contiguous().numpy().data)
            images, labels = images.cuda(), labels.cuda()
            with torch.cuda.amp.autocast():
                # All four evaluations consume randomness, even the two MV controls.
                clean_mv = defense.predict(images)
                clean = defense.clean(images, clean_mv)
                torch.cuda.empty_cache()
                attacked = perturb(backend, model, prompt, tokens, images, labels, cfg)
                robust_mv = defense.predict(attacked)
                robust = defense.defend(attacked)
            results = (clean_mv, clean, robust_mv, robust)
            counts = {}
            for name, scores in zip(totals, results, strict=True):
                if not torch.isfinite(scores).all():
                    raise FloatingPointError(
                        f"Non-finite logits at batch {index}: {name}"
                    )
                counts[name] = (
                    scores.topk(1, dim=1).indices[:, 0].eq(labels).sum().item()
                )
                totals[name] += counts[name]
            seen += len(labels)
            print(
                json.dumps(dict(batch=index, size=len(labels), correct=counts)),
                file=stream,
                flush=True,
            )
            if args.limit_batches and index + 1 >= args.limit_batches:
                break
    if not seen or (not args.limit_batches and seen != len(dataset)):
        raise RuntimeError(f"Unexpected sample count {seen}/{len(dataset)}")
    result = dict(
        seen=seen,
        correct=totals,
        inputs_sha256=data_hash.hexdigest(),
        accuracy={key: 100 * val / seen for key, val in totals.items()},
    )
    write_new(args.output / "result.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=json.loads((ROOT / "configs/targets.json").read_text()),
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path.home() / ".cache/clip/ViT-B-32.pt"
    )
    parser.add_argument("--config", type=Path, default=REFERENCE_PATH)
    parser.add_argument(
        "--limit-batches", type=int, help="Smoke test only, never a reproduction"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("limit must be positive")
    args.data = args.data.resolve(strict=True)
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    backend = load_backend()
    evaluate(args, cfg, backend, *initialize(backend, cfg.seed, args.checkpoint))


if __name__ == "__main__":
    main()
