<div align="center">
<h1>SCOPE: Entanglement Frontier Escape for Source-Free Class Unlearning <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI%202027-1F5FA8?style=flat-square" height="22" /></h1>
<p><i>공식 PyTorch 구현</i></p>
<p><a href="https://huggingface.co/ResearchBrother/scope"><img alt="Hugging Face Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?style=flat-square&labelColor=FFF8DB" height="22" /></a> <img alt="PyTorch 2.6" src="https://img.shields.io/badge/PyTorch%202.6-FFF0EC?style=flat-square&logo=pytorch&logoColor=EE4C2C" height="22" /> <img alt="Python 3.10" src="https://img.shields.io/badge/Python%203.10-EAF2FB?style=flat-square&logo=python&logoColor=3776AB" height="22" /> <img alt="CUDA 12.4" src="https://img.shields.io/badge/CUDA%2012.4-EEF7E0?style=flat-square&logo=nvidia&logoColor=76B900" height="22" /></p>
<p><b>한국어</b> | <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></p>
<h3>☀️ 방문해 주셔서 감사합니다. 오늘도 행복한 하루 보내세요! ☀️</h3>
</div>

## 설치

```bash
git clone https://github.com/unlearn-ml/scope.git
cd scope
pip install -r requirements.txt
pip install .
```

## 사용 방법

**1. 언러닝**: CIFAR-100의 20개 클래스를 SCOPE로 언러닝합니다

```bash
scope unlearn --num-forget 20 --trial 1 --output scope.json
```

**2. 평가**: 해당 20개 클래스를 제외하고 재학습한 모델을 평가합니다

```bash
scope evaluate --num-forget 20 --trial 1 --output retrain.json
```

> **참고:** 처음 실행하면 CIFAR-100 데이터셋과 [🤗 Hugging Face](https://huggingface.co/ResearchBrother/scope)에 공개된 모델이 자동으로 다운로드됩니다.

## 인용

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

## 감사의 글

[ESC](https://github.com/KU-VGI/ESC) 프로젝트를 공개해 주신 KU-VGI에 감사드립니다.
