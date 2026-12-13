<div align="center">
<h1>SCOPE: Entanglement Frontier Escape for Source-Free Class Unlearning <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI%202027-1F5FA8?style=flat-square" height="22" /></h1>
<p><i>官方 PyTorch 实现</i></p>
<p><a href="https://huggingface.co/ResearchBrother/scope"><img alt="Hugging Face Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?style=flat-square&labelColor=FFF8DB" height="22" /></a> <img alt="PyTorch 2.6" src="https://img.shields.io/badge/PyTorch%202.6-FFF0EC?style=flat-square&logo=pytorch&logoColor=EE4C2C" height="22" /> <img alt="Python 3.10" src="https://img.shields.io/badge/Python%203.10-EAF2FB?style=flat-square&logo=python&logoColor=3776AB" height="22" /> <img alt="CUDA 12.4" src="https://img.shields.io/badge/CUDA%2012.4-EEF7E0?style=flat-square&logo=nvidia&logoColor=76B900" height="22" /></p>
<p><a href="README_ko.md">한국어</a> | <a href="README.md">English</a> | <b>简体中文</b></p>
<h3>☀️ 感谢来访，祝您今天心情愉快！☀️</h3>
</div>

## 安装

```bash
git clone https://github.com/unlearn-ml/scope.git
cd scope
pip install -r requirements.txt
pip install .
```

## 使用方法

**1. 遗忘**：用 SCOPE 让模型遗忘 CIFAR-100 中的 20 个类别

```bash
scope unlearn --num-forget 20 --trial 1 --output scope.json
```

**2. 评估**：评估去掉这 20 个类别后重新训练的模型

```bash
scope evaluate --num-forget 20 --trial 1 --output retrain.json
```

> **注意：** 首次运行时会自动下载 CIFAR-100 数据集，以及我们发布在 [🤗 Hugging Face](https://huggingface.co/ResearchBrother/scope) 上的模型。

## 引用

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

## 致谢

感谢 KU-VGI 开源 [ESC](https://github.com/KU-VGI/ESC) 项目。
