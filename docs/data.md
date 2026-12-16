# Inputs

## Weights

Use the [OpenAI ViT-B/32 checkpoint](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt).
Place it at `~/.cache/clip/ViT-B-32.pt` or pass `--checkpoint`.
The evaluator checks SHA-256 before loading. A different CLIP variant, an
OpenCLIP weight file, or fine-tuned weights are not equivalent.

## Datasets

Obtain the official releases under the corresponding dataset terms. The
loader is offline and does not download, repair or overwrite datasets.
Use the directory layout below, relative to `--data`. Preserve test lists,
filenames, capitalization and class metadata. Do not repack as a generic
image folder. The authoritative split sizes and token hashes are in
[configs/splits.json](../configs/splits.json).

| CLI name | Path under data root | Evaluation images | Classes |
|:--|:--|--:|--:|
| cifar10 | cifar-10-batches-py/ (Python distribution, including metadata) | 10000 | 10 |
| STL10 | stl10_binary/ | 8000 | 10 |
| ImageNet | ImageNet/val/ with one directory per synset | 49950 | 999 |
| Caltech101 | caltech101/101_ObjectCategories/ and annotations | 8677 | 101 |
| Caltech256 | caltech256/256_ObjectCategories/ | 30607 | 257 |
| oxfordpet | oxford-iiit-pet/{images,annotations}/ | 3669 | 37 |
| flowers102 | flowers-102/ with jpg/ and .mat split files | 6149 | 102 |
| fgvc_aircraft | fgvc-aircraft-2013b/data/ | 3333 | 100 |
| SUN397 | SUN397/ with ClassName.txt and all class directories | 108754 | 397 |
| Country211 | country211/test/ | 21100 | 211 |
| Food101 | food-101/{images,meta}/ | 25250 | 101 |
| dtd | dtd/dtd/{images,labels}/ | 1880 | 47 |

The TTC ImageNet loader excludes duplicate maillot synset n03710637. Start
with the standard validation tree; the loader applies the exclusion.
Caltech101 omits the background class. Caltech256 includes clutter.
For SUN397 the upstream loader uses filesystem traversal order. We store a
permutation of the lexicographically sorted relative paths, not images or
filenames. It restores the observed full-tree order from the reference data
host and validates its digest. The historical paper run did not save an order
hash. A 7,940-image subset is not an interchangeable split.

The preflight verifies dataset length, tokenized prompts, SUN397 file order,
and first/last image dimensions and labels. The full evaluator hashes all
preprocessed input and label tensors in batch order. Comparing those hashes
between two runs can identify a changed data stream; preflight alone cannot
certify file contents or accuracy.
