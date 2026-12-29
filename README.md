<h2 align="center">LLM2: Let Large Language Models Harness System 2 Reasoning</h2>

<h5 align="center">
<a href="https://arxiv.org/abs/2412.20372"><img src="https://img.shields.io/badge/arXiv-2412.20372-AD1C18.svg?logo=arXiv" alt="arXiv"></a>
<a href="https://aclanthology.org/2025.naacl-short.15/"><img src="https://img.shields.io/badge/NAACL%202025-Accepted-blue.svg" alt="NAACL 2025"></a>
<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</h5>

## 🎉 What's New

- **[2025.01.22]** 🎉 Our paper has been accepted to **NAACL 2025**! ([ACL Anthology](https://aclanthology.org/2025.naacl-short.15/))
- **[2024.12.31]** Repository of LLM2 is released.

## 🎈 Introduction

We introduce LLM2, a novel framework that combines an LLM (System 1) with a process-based verifier (System 2).
Within LLM2, the LLM is responsible for generating plausible candidates, while the verifier provides timely process-based feedback to distinguish desirable and undesirable outputs. The verifier is trained with a pairwise comparison loss on synthetic process-supervision data generated through our token quality exploration strategy.

<div align="center">
<img src="./figs/figure1.png" style="width: 100%;height: 100%">
</div>

## 🚀 Quick Start

This section provides a quick guide to using the **LLM2** framework with `Llama-3.2-1B-Instruct` on the `GSM8k` dataset.

### Step 1: Install Environment

```bash
pip install -r requirements.txt
```

### Step 2: Training

```bash
bash scripts/train_verifier.sh
```

### Step 3: Inference

```bash
bash scripts/evaluate_gsm8k.sh
```

## 📚 Dataset

Datasets for models `Llama-3.2-1B-Instruct`, `Llama-3.2-3B-Instruct`, and `Meta-Llama-3.1-8B-Instruct` are located in the `./dataset` directory. Each dataset file, such as `Llama-3.2-1B-Instruct.jsonl`, follows this structure:

```json
{
  "messages": [
    {"content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?", "role": "user"},
    {"content": "Natalia sold 48 / 2 = 24 clips in May. Natalia sold 48 + 24 = 72 clips altogether in April and May. So the answer is 72.", "role": "assistant"}
  ],
  "samples": [
    [52,220,264],[52,220,264],[53,2166,17],[53,2166,1187],[54,611,489],[54,611,353],[55,220,19],[55,220,662],[56,17,18],[56,17,19],[57,284,353],[57,284,353],[58,220,27203],[58,220,27203],[59,1187,1419],
    [59,1187,17],[68,2166,17],[68,2166,19],[69,489,865],[69,489,353],[70,220,508],[70,220,914],[71,1187,2166],[71,1187,914],[74,5332,717],[74,5332,1187],[87,5332,8929],[87,5332,8929]
  ]
}
```

- **`messages`**: OpenAI-style chat messages.  
- **`samples`**: List of sampled negative tokens. Each triplet contains:
  - **Token position** (after applying the chat template and tokenizing `messages`).
  - **Ground truth token ID**.
  - **Negative token ID**.

## 📑 Citation

If you find this repository useful, please consider giving star and citing our paper:

```bibtex
@inproceedings{yang-etal-2025-llm2,
    title = "{LLM}2: Let Large Language Models Harness System 2 Reasoning",
    author = "Yang, Cheng and Shi, Chufan and Li, Siheng and Shui, Bo and Yang, Yujiu and Lam, Wai",
    booktitle = "Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 2: Short Papers)",
    month = apr,
    year = "2025",
    address = "Albuquerque, New Mexico",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.naacl-short.15/",
    pages = "168--177",
}
```
