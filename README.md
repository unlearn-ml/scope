<div align="center">
<h1>SCOPE: Entanglement Frontier Escape for Source-Free Class Unlearning <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI%202027-1F5FA8?style=flat-square" height="22" /></h1>
<p><i>Official PyTorch implementation</i></p>
<p><a href="https://huggingface.co/ResearchBrother/scope"><img alt="Hugging Face Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?style=flat-square&labelColor=FFF8DB" height="22" /></a> <img alt="PyTorch 2.6" src="https://img.shields.io/badge/PyTorch%202.6-FFF0EC?style=flat-square&logo=pytorch&logoColor=EE4C2C" height="22" /> <img alt="Python 3.10" src="https://img.shields.io/badge/Python%203.10-EAF2FB?style=flat-square&logo=python&logoColor=3776AB" height="22" /> <img alt="CUDA 12.4" src="https://img.shields.io/badge/CUDA%2012.4-EEF7E0?style=flat-square&logo=nvidia&logoColor=76B900" height="22" /></p>
<p><a href="README_ko.md">한국어</a> | <b>English</b> | <a href="README_zh.md">简体中文</a></p>
<h3>☀️ Thanks for stopping by. Have a great day! ☀️</h3>
</div>

## Installation

```bash
git clone https://github.com/unlearn-ml/scope.git
cd scope
pip install -r requirements.txt
pip install .
```

## Usage

**1. Unlearn** 20 classes of CIFAR-100 with SCOPE

```bash
scope unlearn --num-forget 20 --trial 1 --output scope.json
```

**2. Evaluate** the model retrained without those 20 classes

```bash
scope evaluate --num-forget 20 --trial 1 --output retrain.json
```

> **Note:** The first run downloads CIFAR-100 and our models from [🤗 Hugging Face](https://huggingface.co/ResearchBrother/scope).

## Citation

```bibtex
@misc{cai2026scope,
      title={SCOPE: Entanglement Frontier Escape for Source-Free Class Unlearning},
      author={Junhao Cai and Dohun Kim and Sung Il Choi and Juhyun Park and Chengjun Jin and Dowon Kim and Changhee Joo},
      year={2026},
      eprint={2608.02058},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.02058},
}
```

## Acknowledgments

We thank KU-VGI for sharing the [ESC](https://github.com/KU-VGI/ESC) repository.
