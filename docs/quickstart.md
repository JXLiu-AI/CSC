# Reproducing Table 1

[CSC home](../README.md) · [Data and weights](data.md) · [Results and protocol](reproduction.md)

## Install

Use Linux x86-64, one NVIDIA GPU, a CUDA 11.8 compatible driver, Git and Conda.
The reference machine uses an RTX 3090 (24 GB). Run from the checkout root.

```bash
git clone https://github.com/JXLiu-AI/CSC.git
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
Only files matching [ttc.sha256](../ttc.sha256) are installed.

## Reproduce CIFAR-10 first

Prepare [the dataset and the OpenAI ViT-B/32 checkpoint](data.md).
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
or an invalid run. The seed is fixed by the [reference configuration](../configs/table1.json).

## Smoke and regression tests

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

## Compare against the paper or the archive

The [run archive](../evidence) holds measured counts and input digests,
not predictions or images. The commands answer different questions:

```bash
python -m csc.verify runs/full --datasets dtd ImageNet
python -m csc.compare runs/full --datasets dtd ImageNet
```

The first checks two-decimal paper values. The second checks independently
generated runs against archived input streams and per-batch counts. A match
to the archive can still differ from the paper. The six-dataset continuous
RNG [diagnostic](reproduction.md#continuous-rng-diagnostic) is separate.
