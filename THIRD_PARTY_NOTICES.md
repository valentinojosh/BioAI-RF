# Third-party data, weights, and software

The repository's MIT license applies to its original software. The following sources and their
terms apply independently.

## Data

- **PneumoniaMNIST** is part of MedMNIST+ v3.0, published by Jiancheng Yang and colleagues. The
  Zenodo record specifies CC BY 4.0 for this subset. Cite Yang et al., *MedMNIST v2*, and the
  original pediatric chest X-ray study by Kermany et al. If reusing dataset content, credit its
  source, include the applicable license, and identify modifications. [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652) · [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8) · [Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010)
- **MedMNIST-C v0.1.0** was released by Francesco Di Salvo, Sebastian Doerrich, and Christian Ledig.
  Zenodo record 11471504 independently declares `metadata.license.id = cc-by-4.0` for the dataset.
  The corruption benchmark is derived from MedMNIST+; cite both publications and identify the
  benchmark transformations if redistributing permitted derived images. [Zenodo record](https://doi.org/10.5281/zenodo.11471504) · [Zenodo record metadata](https://zenodo.org/api/records/11471504) · [Benchmark paper](https://arxiv.org/abs/2406.17536)
- BioAI-RF distributes aggregate results and figures generated from its recorded model outputs. Obtain image archives from their original distributors and follow the applicable attribution and modification terms. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Official augmentation software

The revised training strategy uses the unmodified Gaussian methods from Francesco Di Salvo and
colleagues’ MedMNIST-C 0.1.0 PyPI wheel, which supplies an Apache-2.0 license. The selected methods invoke NumPy and torchvision/Pillow. Their source and parameters are read from the publisher’s verified distribution. [MedMNIST-C 0.1.0 on PyPI](https://pypi.org/project/medmnistc/0.1.0/)

## Archived pretrained weights

The archived preliminary baseline initialized ResNet-18 with torchvision's `IMAGENET1K_V1` checkpoint
`resnet18-f37072fd.pth`. torchvision's BSD-3-Clause license covers the library source. torchvision
directs users of pretrained models to consider the original training dataset terms. The project
retains the file in its local legacy archive. The active protocol initializes both models
randomly. [torchvision model documentation](https://docs.pytorch.org/vision/stable/models.html) · [ResNet-18 weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [ImageNet access terms](https://www.image-net.org/download.php)

## Software

Significant dependencies include PyTorch, torchvision, NumPy, and scikit-learn under BSD-3-Clause,
PyYAML under MIT, Pillow under MIT-CMU, Matplotlib under its PSF-based license, and development tools pytest and Ruff
under MIT. Exact package versions are listed in the [Windows dependency lock](requirements/windows-py313.txt).
MedMNIST's Apache-2.0-licensed Python metadata was consulted to verify the PneumoniaMNIST release
and class map. BioAI-RF reads the published arrays directly. License files distributed with each
wheel govern the installed copies.
