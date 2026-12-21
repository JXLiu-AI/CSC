# [![CSC: Cauchy-Schwarz Consistency for Test-Time Robustness in Vision-Language Models (KDD 2027)](docs/csc-banner.svg)](https://doi.org/10.1145/3862868.3871224)

<p align="center">
  Jiaxiang Liu · Jiawei Du · Feifei Shao · Xiao Liu · Qingyuan Yang · Jiang Cai · Mingkun Xu
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3862868.3871224"><b>Paper</b></a> &nbsp; / &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; / &nbsp;
  <a href="docs/data.md"><b>Data &amp; weights</b></a> &nbsp; / &nbsp;
  <a href="docs/reproduction.md#measured-runs"><b>Results</b></a> &nbsp; / &nbsp;
  <a href="#citation"><b>BibTeX</b></a>
</p>

**CSC defends CLIP at test time by updating the input image, not the model.**
It uses predictions from multiple views to estimate what the image depicts.
These predictions define a soft text anchor that guides the image update
toward plausible class semantics.

## Results

With ViT-B/32 under PGD-10 (1/255), CSC improves average robust accuracy
from **42.86% to 57.08%** over TTC in Table 1. The repository includes
[per-batch counts](evidence) for CSC across all 12 datasets.

| Method | Source | Clean accuracy | Robust accuracy |
|:---|:---|---:|---:|
| TTC | Paper | 62.12% | 42.86% |
| **CSC** | Paper | 61.88% | 57.08% |
| **CSC** | Archived runs | 61.97% | 57.06% |

Each dataset has equal weight. The archived runs use an RTX 3090 for three
datasets and an H20 for nine. Only CIFAR-10 matches both paper values to two
decimals. [See all 12 comparisons and implementation differences.](docs/reproduction.md#measured-runs)

## Quick start

### Inspect the results without a GPU

With Python 3.11 or newer, rebuild the results table from the saved counts.
This runs locally without model weights, datasets or third-party packages.

```bash
git clone https://github.com/JXLiu-AI/CSC.git
cd CSC
python -m csc.archive
```

### Run CSC on CIFAR-10

On Linux with an NVIDIA GPU, [install the environment](docs/quickstart.md#install)
and [prepare CIFAR-10 and the ViT-B/32 checkpoint](docs/data.md).
From the repository root, set `DATA` to the parent of `cifar-10-batches-py/`:

```bash
export DATA=/path/to/data
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python -m csc.inspect_data --data "$DATA" --datasets cifar10
python -m csc.table1 --data "$DATA" --output runs/reference --datasets cifar10
python -m csc.verify runs/reference --datasets cifar10
```

**CIFAR-10 target:** 10,000 test images, 80.60% clean and 66.09% robust accuracy.

| Next step | Guide |
|:---|:---|
| Check the first batch | [Smoke and regression tests](docs/quickstart.md#smoke-and-regression-tests) |
| Run the full benchmark | [Evaluate all 12 splits](docs/quickstart.md#evaluate-all-12-splits) |
| Interpret a mismatch | [Paper vs. archive](docs/quickstart.md#compare-against-the-paper-or-the-archive) |

## How CSC works

[![CSC pipeline: frozen CLIP encoders, multi-view soft anchors and a cross-modal input update](docs/csc-pipeline.png)](docs/csc-pipeline.png)

1. **Warm up.** Take five preliminary steps on the attacked input before estimating its class.
2. **Build soft anchors.** Aggregate predictions from 32 views, sharpen the class distribution and use it to weight the frozen text embeddings.
3. **Update the input.** Starting from a fresh perturbation, take two steps that combine feature escape with Soft-Anchor Cross-modal Uniformity (SACU).

SACU scores every image against every anchor in the batch. Changing batch
composition can therefore change an image's update. The [Table 1 configuration](configs/table1.json)
uses the original unshuffled loaders, batch size 256 and seed 1.

[Defense and SACU](csc/defense.py) · [View generation](csc/views.py) · [Evaluation](csc/evaluate.py) · [Verification](csc/verify.py) · [Implementation notes](docs/reproduction.md#paper-and-implementation)

## Citation

```bibtex
@inproceedings{liu2027csc,
  title     = {Cauchy--Schwarz Consistency for Test-Time Robustness in Vision--Language Models},
  author    = {Liu, Jiaxiang and Du, Jiawei and Shao, Feifei and Liu, Xiao and
               Yang, Qingyuan and Cai, Jiang and Xu, Mingkun},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  doi       = {10.1145/3862868.3871224}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable metadata.

## Related work and acknowledgments

[SCC (ICML 2026)](https://proceedings.mlr.press/v306/liu26ac.html) combines
semantic and spatial consistency. Both SCC and CSC use warm-up and multi-view
predictions; CSC guides the update with batch-wide image-anchor affinity.

We use [TTC](https://github.com/Sxing2/CLIP-Test-time-Counterattacks) for the
CLIP implementation, prompt/data utilities and attacks, [OpenAI CLIP](https://github.com/openai/CLIP)
for model weights, and [AutoAttack](https://github.com/fra31/auto-attack) as
an upstream dependency. Third-party sources, weights, and datasets are not
redistributed here. Follow their respective terms.
