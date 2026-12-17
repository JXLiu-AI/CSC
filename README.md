# CSC | KDD 2027

**Cauchy-Schwarz Consistency for Test-Time Robustness in Vision-Language Models**

[Paper](https://doi.org/10.1145/3862868.3871224) · [Results](docs/reproduction.md#measured-runs) · [Data](docs/data.md) · [Configuration](configs/table1.json) · [Cite](CITATION.cff)

CSC optimizes test images while keeping CLIP frozen. A warm-up and a multi-view
predictor estimate soft text anchors. The main input update combines feature
escape with a batch-wide cross-modal affinity (SACU).

![CSC: warm-up and multi-view predictions produce soft anchors for input optimization](docs/csc-pipeline.png)

## Table 1 at a glance

ViT-B/32, PGD-10 (1/255), seed 1, batch size 256, original unshuffled
loaders. This repository covers the CSC column, not all baselines or attacks.

| Mean across 12 datasets | Clean | Robust |
|:--|--:|--:|
| Paper | 61.88% | 57.08% |
| Archived runs | 61.97% | 57.06% |

All 12 splits were evaluated, three on RTX 3090 and nine on H20. The means
are close, but only CIFAR-10 matches both paper values to two decimals.
See the [per-dataset differences and protocol notes](docs/reproduction.md).

**Inspect the saved runs** from the checkout root with Python 3.11+.
No downloads, GPU or Python packages are needed for this check:

```bash
python -m csc.archive
```

This validates archived counts and prints a comparison table. It does not
run inference. For a fresh evaluation, follow the steps below.

## Install

Use Linux x86-64, one NVIDIA GPU, a CUDA 11.8 compatible driver, Git and Conda.
The reference machine uses an RTX 3090 (24 GB). Run from the checkout root.

```bash
git clone git@github.com:JXLiu-AI/CSC.git
cd CSC
conda create -n csc --file env/linux-64.lock
conda activate csc
python -m pip install -r env/extras.txt
python -m csc.dependencies
python -m unittest discover -s tests -v
```

The explicit Conda file pins platform builds. If an archive is unavailable,
`conda env create -f environment.yml` is a less strict alternative to the
Conda and pip install steps. For offline TTC installation, use
`python -m csc.dependencies --archive /path/to/ttc.zip` with the
[upstream archive](https://github.com/Sxing2/CLIP-Test-time-Counterattacks/archive/793fbff69cd7b63881e761e9a73a38e76b3ce5bf.zip).
Only files matching [ttc.sha256](ttc.sha256) are installed.

## Reproduce CIFAR-10 first

Prepare [the dataset and the OpenAI ViT-B/32 checkpoint](docs/data.md).
Set the data root to the parent of `cifar-10-batches-py`. The default
checkpoint location is `~/.cache/clip/ViT-B-32.pt`.

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export DATA=/path/to/data
python -m csc.inspect_data --data "$DATA" --datasets cifar10
python -m csc.table1 --data "$DATA" --output runs/reference --datasets cifar10
python -m csc.verify runs/reference --datasets cifar10
```

The comparison checks **10,000 images**, targeting **80.60% clean / 66.09%
robust**. An exit code of 1 from the verifier means a mismatch, missing data,
or an invalid run. The command never searches for a seed that matches.

For a GPU regression test against the four first-batch CIFAR-10 counts on the
reference setup (not a paper accuracy check):

```bash
CSC_TEST_DATA="$DATA" python -m unittest discover -s tests -p test_gpu.py -v
```

Set `CSC_TEST_CHECKPOINT` for a nondefault checkpoint. For an unscored smoke
test that keeps the run files:

```bash
python -m csc.evaluate --dataset cifar10 --data "$DATA" --limit-batches 1 --output runs/smoke
```

## Evaluate all 12 splits

```bash
python -m csc.table1 --data "$DATA" --output runs/full
python -m csc.verify runs/full
```

Both commands return exit code 1 if any paper value differs, **even when
all datasets finished**. Check for `MISMATCH` versus `INCOMPLETE/INVALID`.
The runner checks data before starting, creates a new process per dataset,
and refuses to overwrite a run. Use `--datasets dtd oxfordpet` for a subset,
or `--checkpoint /path/to/ViT-B-32.pt` to override the checkpoint location.
Each folder contains the run manifest, per-batch integer counts and a final
JSON result. A partial run has no valid final result. Never combine shuffled
or limited runs with reference results.

## Distinguish paper agreement from run agreement

The [run archive](evidence) holds measured counts and input digests,
not predictions or images. The commands answer different questions:

```bash
python -m csc.verify runs/full --datasets dtd ImageNet
python -m csc.compare runs/full --datasets dtd ImageNet
```

The first checks two-decimal paper values. The second checks independently
generated runs against archived input streams and per-batch counts. A match
to the archive can still differ from the paper. The six-dataset continuous
RNG [diagnostic](docs/reproduction.md#continuous-rng-diagnostic) is separate.

## Implementation

[SCC (ICML 2026)](https://proceedings.mlr.press/v306/liu26ac.html) and CSC
both use warm-up and multi-view predictions. SCC combines semantic and
spatial consistency. In CSC, SACU scores all image-anchor pairs in a batch,
so changing which images share a batch can change an individual update.
The reference results use dataset order, not shuffled batches.

- [CSC and SACU](csc/defense.py): warm-up, soft anchors, input optimization and prediction.
- [Views](csc/views.py): batch-shared AugMix and Gaussian noise.
- [Evaluation](csc/evaluate.py): frozen CLIP, upstream attacks, input digest and metrics.
- [Verification](csc/verify.py): count checks and two-decimal paper comparison.

The [reference configuration](configs/table1.json) specifies warm-up steps
(5), SACU temperature (0.1) and sharpening temperature (0.5). Use a separate
JSON file with `csc.evaluate --config` for ablations. See the
[implementation notes](docs/reproduction.md#paper-and-implementation) for
the loss scaling and how the views are combined.

## Acknowledgments

We use [TTC](https://github.com/Sxing2/CLIP-Test-time-Counterattacks) for the
CLIP implementation, prompt/data utilities and attacks, [OpenAI CLIP](https://github.com/openai/CLIP)
for model weights, and [AutoAttack](https://github.com/fra31/auto-attack) as
an upstream dependency. Third-party sources, weights, and datasets are not
redistributed here. Follow their respective terms.
