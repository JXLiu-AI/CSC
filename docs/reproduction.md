# Reproduction record

## What has been checked

- An earlier run of the original research script on the entire CIFAR-10 test
  set recorded **80.60% clean / 66.09% robust**, matching Table 1 at two decimals.
  This is a historical observation, not a run of this refactor.
- A side-by-side check of this CSC core against that script on 256 real CIFAR-10
  images, using the same frozen model, images and RNG state, gave maximum absolute
  error 0 for the two multi-view controls, two defended logit tensors, clean
  perturbation, warm-up perturbation and adversarial-input defense perturbation.
  CUDA RNG states also matched. This is a batch test, not a full-dataset score.
- All twelve splits have full runs with per-batch counts. These runs use
  unshuffled loaders. Batch composition affects the all-pairs objective;
  these are not the shuffled measurements from the rebuttal.
- Full numerical parity across Table 1 **has not been established**. The
  historical source hash is
  `15d40d848a97538e28fedfaf3c0b8e88c1bc614efd112b2ef7762810c4006002`.
  The original executable and RNG state for each paper cell were not archived
  with every score.

## Measured runs

Run `python -m csc.archive` from the repository root to regenerate the
table from the batch logs. Accuracies are percentages; each delta is replay
minus paper in percentage points. Each dataset receives equal weight, and
the means are computed before rounding.

| Dataset | GPU | Paper clean | Replay | Delta | Paper robust | Replay | Delta |
|:--|:--|--:|--:|--:|--:|--:|--:|
| cifar10 | RTX 3090 | 80.60 | 80.60 | +0.00 | 66.09 | 66.09 | +0.00 |
| STL10 | H20 | 94.55 | 94.65 | +0.10 | 90.19 | 90.44 | +0.25 |
| ImageNet | H20 | 54.47 | 54.48 | +0.01 | 50.23 | 50.23 | +0.00 |
| Caltech101 | H20 | 85.62 | 85.42 | -0.20 | 80.29 | 80.57 | +0.28 |
| Caltech256 | H20 | 79.55 | 79.78 | +0.23 | 75.78 | 75.97 | +0.19 |
| oxfordpet | RTX 3090 | 86.86 | 87.52 | +0.66 | 79.61 | 79.12 | -0.49 |
| flowers102 | H20 | 61.55 | 61.51 | -0.04 | 54.56 | 54.45 | -0.11 |
| fgvc_aircraft | H20 | 15.06 | 15.48 | +0.42 | 13.41 | 13.05 | -0.36 |
| SUN397 | H20 | 59.10 | 59.24 | +0.14 | 57.79 | 57.71 | -0.08 |
| Country211 | H20 | 11.34 | 11.44 | +0.10 | 8.91 | 8.79 | -0.12 |
| Food101 | H20 | 78.00 | 77.70 | -0.30 | 76.50 | 76.73 | +0.23 |
| dtd | RTX 3090 | 35.85 | 35.85 | +0.00 | 31.60 | 31.54 | -0.06 |
| **Mean** |  | 61.88 | 61.97 | +0.09 | 57.08 | 57.06 | -0.02 |

Each split ran in its own process. The archives capture two environments:

| Archive | Splits | Python | PyTorch | torchvision | CUDA |
|:--|--:|:--|:--|:--|:--|
| [RTX 3090](../evidence/rtx3090) | 3 | 3.11.11 | 2.0.1 | 0.15.2 | 11.8 |
| [H20](../evidence/h20) | 9 | 3.11.15 | 2.1.2 | 0.16.2 | 12.1 |

The environment lock targets the RTX 3090 setup. These are not paired
hardware comparisons. The original manifests retain the source hashes and
software versions at evaluation time. The archived evaluator hard-coded
the three settings now exposed in [table1.json](../configs/table1.json):
`warmup_steps=5`, `sacu_temperature=0.1` and `sharpen_temperature=0.5`.
The reader supplies those values for legacy manifests without changing them.

## Original script checks

These additional checks cover only three datasets, not all twelve.
Percentages are clean / robust. The reference script is
run separately, not imported into the packaged implementation. The CIFAR-10
reference is historical. The [reference log summary](../evidence/reference.json)
contains the source and log checksums and the four reported top-1 values.
The original logs use the historical label `ttc` for the **defended CSC**
scores. This does not denote a run of the TTC baseline.

| Dataset | Images | Packaged CSC | Reference script | Table 1 |
|:--|--:|:--|:--|:--|
| CIFAR-10 | 10000 | 80.60 / 66.09 | 80.60 / 66.09 | 80.60 / 66.09 |
| DTD | 1880 | 35.85 / 31.54 | 35.85 / 31.54 | 35.85 / 31.60 |
| OxfordPets | 3669 | 87.52 / 79.12 | 87.52 / 79.12 | 86.86 / 79.61 |

The full CIFAR-10 run (8,060 clean and 6,609 robust predictions correct)
started before the explicit split checks were introduced, using the upstream
loader directly. DTD and OxfordPets used the guarded loader. All three
runs used the same defense and view code as the nine H20 evaluations.
Per-run manifests preserve the actual source hashes. The archived runs
predate the configuration refactor; the default behavior was checked on
synthetic inputs, not by rerunning all datasets after that change.

For DTD, 593 of 1,880 adversarial predictions were correct. The paper's
31.60% corresponds to 594. The discrepancy is also present in the unmodified
script under this configuration. We have not recovered the original command
and data stream for this cell. The archive is not used by the evaluator.

## Protocol decisions

1. ViT-B/32 in evaluation mode, parameters frozen. Input gradient calculations
   run under CUDA autocast. No oracle labels enter the defense. True labels
   are used for generating the evaluation perturbation and scoring.
2. Seed 1, batch size 256, no shuffling, 32 workers. Each invocation starts from
   the same seed. Historical multi-dataset commands sometimes seeded **once**
   before running several datasets. Their later RNG states can differ from
   independent runs. Do not equate these protocols or choose a run by score.
3. PGD-10 uses an L-infinity radius and step of 1/255. The attack is against
   frozen CLIP, not adaptive BPDA/EOT. The defense uses radius 4/255, step 1/255,
   two main steps, threshold 0.2 and trajectory exponent coefficient 2.
4. For attacked inputs, five warm-up steps estimate anchors only. For each of
   32 views the AugMix transform is shared within a batch; independent Gaussian
   noise has standard deviation 8/255. The code applies softmax to **mean logits**
   and sharpens probabilities at temperature 0.5. Clean evaluation uses hard
   pseudo-labels from the margin-gated prediction, without that warm-up.
5. The main update restarts from a random perturbation of the input and ascends
   summed squared feature escape plus `lambda_cm` times the global log-sum-exp
   of normalized image/anchor similarities divided by 0.1. The final perturbation
   combines the random start and intermediate iterates. This is not full CS.
6. The order of clean MV, clean CSC, PGD, attacked MV, warm-up, soft anchor,
   and attacked CSC computations matters. Do not skip the MV controls: they
   advance the same RNG stream. The prediction gate compares the top-two
   single-view probability margin to 1.0.

## Paper and implementation

The current manuscript describes a weight of 5 and probability averaging.
The historical replay command uses **5000** as a direct multiplier on the
summed-loss implementation, with no implicit division by 1000. Mean logits
followed by softmax is not generally equal to averaging probabilities.
The default settings follow the executable behavior. To disable warm-up in
an ablation, set `warmup_steps` to zero: anchors then use the attacked image
directly. Both temperatures must be positive. Anchor estimation uses at least
four views and a noise scale of at least 0.25/255, even if the prediction
settings are lower.

## Continuous RNG diagnostic

The historical six-dataset comparison called the model once and evaluated
these splits in this order. To reproduce that launch pattern, not a guaranteed
set of scores:

```bash
python -m csc.sequence --data "$DATA" --output runs/sequence \
    --datasets cifar10 STL10 ImageNet Caltech101 oxfordpet dtd
```

The same model and RNG streams are reused across splits. An abbreviated sequence
is not equivalent. The manifest records the ordered list; `csc.verify` refuses
to count these runs as independent Table 1 checks. This is an alternative
diagnostic, not an assertion that Table 1 was collected in this order.

In a one-batch diagnostic with N=32 and seed 1, the first DTD batch had
87/256 correct robust predictions when run independently and 80/256 when
preceded by one CIFAR-10 batch in the same process. This demonstrates
sensitivity to the RNG stream. It does not identify the exact cause of any
paper discrepancy.

## Reading the output

`clean` and `robust` are CSC. The two `*_mv` fields are predictions without
counter-optimization, not the paper's single-view CLIP or TTC columns.
`configs/targets.json` lists [clean, robust] percentages per dataset. The
verifier recomputes both accuracies from batch counts, checks the expected
sample count, configuration, prompts and checkpoint, and compares to the
reported percentages rounded to two decimals. It checks numerical agreement,
not cryptographic execution provenance. Source and input digests are recorded
to help compare runs. A different device, decoder, library build, sample
ordering or RNG schedule can change results.

To explore a different setting, pass a separate JSON via `--config` to
`python -m csc.evaluate`. The loader supports `shuffle: true` using a seeded
PyTorch generator, not the separate per-image randomization from the rebuttal.
Do not label such a run a Table 1 reproduction. Keep the default config and
targets unchanged.
