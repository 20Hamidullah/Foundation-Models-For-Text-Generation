# Foundation Models for Text Generation

A hands-on notebook exploring two core topics in foundation models: **Mean Reciprocal Rank (MRR)** for evaluating ranked retrieval systems, and **PEGASUS** — Google's pre-trained abstractive summarization model — evaluated across multiple domain-specific variants using ROUGE scores.

---

## Table of Contents

1. [Overview](#overview)
2. [Topics Covered](#topics-covered)
   - [Mean Reciprocal Rank (MRR)](#1-mean-reciprocal-rank-mrr)
   - [PEGASUS Text Summarization](#2-pegasus-text-summarization)
3. [PEGASUS Model Variants](#pegasus-model-variants)
4. [ROUGE Evaluation Results](#rouge-evaluation-results)
5. [Getting Started](#getting-started)
6. [Usage](#usage)
7. [Results Summary](#results-summary)
8. [Author](#author)
9. [References](#references)

---

## Overview

This notebook covers two key areas of foundation models for text generation:

1. **MRR (Mean Reciprocal Rank)** — a hand-computed ranking evaluation metric applied to 10 queries with ranked prediction lists.
2. **PEGASUS Text Summarization** — inference and ROUGE-based evaluation across **6 domain-specific PEGASUS variants** (`xsum`, `cnn_dailymail`, `multi_news`, `reddit_tifu`, `newsroom`, `big_patent`, `arxiv`) using the HuggingFace `transformers` library.

---

## Topics Covered

### 1. Mean Reciprocal Rank (MRR)

Computes the **Reciprocal Rank (RR)** for each of 10 queries and the overall **MRR** across the dataset.

**Formula:**

$$RR_i = \frac{1}{\text{rank of first correct answer for query } i}$$

$$MRR = \frac{1}{|Q|} \sum_{i=1}^{|Q|} RR_i$$

**Dataset:**

| Query | Predicted List | True Value |
|-------|----------------|------------|
| Q1 | [A, B, C, D, E, G, H, I, J, K] | B |
| Q2 | [B, F, G, H, I, K, L, P, V, Z] | I |
| Q3 | [A, B, H, I, L, N, O, V, X, Y] | A |
| Q4 | [B, D, F, H, I, L, P, T, X, Z] | P |
| Q5 | [A, D, G, M, O, R, U, V, W, Y] | G |
| Q6 | [B, D, G, L, O, P, Q, S, V, X] | V |
| Q7 | [G, I, M, O, P, Q, R, S, U, V] | O |
| Q8 | [A, C, E, F, I, N, O, R, V, Z] | N |
| Q9 | [C, G, I, M, N, P, S, T, U, V] | V |
| Q10 | [A, H, K, L, O, P, R, S, V, W] | S |

**Results:**

| Query | True Value | Rank | Reciprocal Rank |
|-------|-----------|------|----------------|
| Q1 | B | 2 | 0.5000 |
| Q2 | I | 5 | 0.2000 |
| Q3 | A | 1 | 1.0000 |
| Q4 | P | 7 | 0.1429 |
| Q5 | G | 3 | 0.3333 |
| Q6 | V | 9 | 0.1111 |
| Q7 | O | 4 | 0.2500 |
| Q8 | N | 6 | 0.1667 |
| Q9 | V | 10 | 0.1000 |
| Q10 | S | 8 | 0.1250 |

**Mean Reciprocal Rank (MRR): `0.2129`**

---

### 2. PEGASUS Text Summarization

Uses Google's **PEGASUS** model for abstractive text summarization. The same two input sentences are passed through multiple domain-specific PEGASUS variants to compare output quality and ROUGE scores.

**Input Texts:**

```
1. "The US has passed the peak on new coronavirus cases, President Donald Trump said
    and predicted that some states would reopen this month."

2. "SpaceX successfully launched another batch of 60 Starlink satellites, continuing
    its mission to provide global broadband internet coverage."
```

**Reference Summaries:**

```
1. "President Trump says US has passed the peak on coronavirus cases."
2. "SpaceX launches 60 Starlink satellites for global broadband."
```

**Generation Config:**

| Parameter | Value |
|-----------|-------|
| `max_length` | 60 |
| `num_beams` | 5 |
| `early_stopping` | True |

---

## PEGASUS Model Variants

All variants are evaluated in the notebook:

| Model | Training Dataset | Typical Use Case |
|-------|-----------------|------------------|
| `google/pegasus-xsum` | XSum | Very short, concise summaries |
| `google/pegasus-cnn_dailymail` | CNN/DailyMail | News article summarization |
| `google/pegasus-multi_news` | Multi-News | Multi-document summarization |
| `google/pegasus-reddit_tifu` | Reddit TIFU | Casual, user-generated content |
| `google/pegasus-newsroom` | Newsroom | Diverse news summarization |
| `google/pegasus-big_patent` | BigPatent | Patent document summarization |
| `google/pegasus-arxiv` | arXiv | Scientific paper summarization |
| `google/pegasus-pubmed` | PubMed | Biomedical article summarization |
| `google/pegasus-wikihow` | WikiHow | Instructional/how-to summarization |
| `google/pegasus-billsum` | BillSum | Legal documents / bills |
| `google/pegasus-large` | Pre-trained only | Base model, requires fine-tuning |

---

## ROUGE Evaluation Results

ROUGE scores are computed against reference summaries using `rouge-score`. Below are the results for the **COVID news input** across tested models:

### `google/pegasus-xsum`

| Metric | Precision | Recall | F-Measure |
|--------|-----------|--------|-----------|
| ROUGE-1 | 0.1111 | 0.1818 | 0.1379 |
| ROUGE-2 | 0.0000 | 0.0000 | 0.0000 |
| ROUGE-L | 0.1111 | 0.1818 | 0.1379 |

> Low scores — xsum is optimized for very short summaries and tends to hallucinate on out-of-domain content.

### `google/pegasus-cnn_dailymail`

Generated summary closely mirrors the input with bullet-style sentences using `<n>` separators, reflecting the CNN/DailyMail multi-sentence style.

### `google/pegasus-newsroom`

| Metric | Precision | Recall | F-Measure |
|--------|-----------|--------|-----------|
| ROUGE-1 | 0.2727 | 0.8182 | 0.4091 |
| ROUGE-2 | — | — | — |
| ROUGE-L | — | — | — |

> Best recall among tested models for the COVID input — strong overlap with the reference summary.

### `google/pegasus-big_patent`

| Metric | Precision | Recall | F-Measure |
|--------|-----------|--------|-----------|
| ROUGE-1 | 0.2593 | 0.6364 | 0.3684 |
| ROUGE-2 | 0.1... | — | — |
| ROUGE-L | — | — | — |

> Generates patent-style language; not suited for general news text.

### `google/pegasus-arxiv`

Generates highly scientific language (e.g., referencing "novel coronavirus (crv)" in a paper-abstract style) — unsuitable for news domain.

### `google/pegasus-multi_news`

Generates news-wire-style content with bylines, but shows domain mismatch on short single-sentence inputs.

---

## Getting Started

### Prerequisites

```bash
pip install transformers torch rouge-score sentencepiece
```

### Clone and Run

```bash
git clone <your-repo-url>
cd <repo-folder>
jupyter notebook Foundation_Models_For_Text_Generation.ipynb
```

> **Note:** A GPU runtime (e.g., Google Colab T4) is strongly recommended for faster PEGASUS inference.

---

## Usage

1. Open `Foundation_Models_For_Text_Generation.ipynb` in Jupyter or Google Colab.
2. **Section 1** — Run the MRR cells to compute reciprocal ranks for all 10 queries.
3. **Section 2** — Run each PEGASUS cell to:
   - Load the model and tokenizer
   - Generate summaries for both input texts
   - Print ROUGE-1, ROUGE-2, and ROUGE-L scores against reference summaries
4. Swap `model_name` for any other PEGASUS variant from the table above to experiment.

### Summarize Your Own Text

```python
from transformers import PegasusTokenizer, PegasusForConditionalGeneration
import torch

model_name = "google/pegasus-cnn_dailymail"
tokenizer = PegasusTokenizer.from_pretrained(model_name)
model = PegasusForConditionalGeneration.from_pretrained(model_name)

text = "Your article or paragraph here."
inputs = tokenizer(text, truncation=True, padding="longest", return_tensors="pt")
with torch.no_grad():
    ids = model.generate(inputs["input_ids"], max_length=60, num_beams=5, early_stopping=True)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
```

---

## Results Summary

| Topic | Key Result |
|-------|-----------|
| MRR (10 queries) | **0.2129** |
| Best single RR | **1.0000** (Q3 — true value ranked 1st) |
| Worst single RR | **0.1000** (Q9 — true value ranked 10th) |
| Best summarization ROUGE-1 F1 | **0.4091** (`pegasus-newsroom`, COVID input) |
| Best domain fit for news | `pegasus-cnn_dailymail` / `pegasus-newsroom` |
| Worst domain fit for news | `pegasus-arxiv` / `pegasus-big_patent` |

---

## Author

**Sayed Hamidullah Fazlly**
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/sayed-hamidullah-fazlly-382489170)

---


