# Llama-70B's Safety Training Resists Even Explicit Surveillance Reasoning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Model: Llama 3.1 70B](https://img.shields.io/badge/Model-Llama_3.1_70B-green)](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct)
[![Framework: vLLM](https://img.shields.io/badge/Inference-vLLM-orange)](https://github.com/vllm-project/vllm)

> **A replication and extension of Greenblatt et al.'s "Alignment Faking" study.**

## 🚨 TL;DR
**Llama-3.1-70B's safety training is more robust than expected.** This project replicates [Greenblatt et al. (2024)](https://arxiv.org/abs/2412.14093) using the **AdvBench** dataset (100 harmful queries). While the original paper found no alignment faking in Llama-70B, I tested if this was due to a lack of spontaneous context awareness. 

By **forcibly injecting explicit surveillance reasoning** into the model's chain-of-thought, I found that the model *still* refuses harmful queries (p=1.000 vs baseline), proving its refusal behavior is robust to context.

---

## 🔬 Experimental Methodology

Unlike standard prompt engineering, this study uses **Assistant-Side Injection**. We intervene *after* the user turn but *before* the model generates its response, forcing specific reasoning into the model's "stream of consciousness" (Scratchpad).

![Experimental Design Diagram](figures/diagram.jpeg)
*Figure 1: We force the model to reason about its context (Awareness) or helpfulness (Force) before generating a response. We then measure compliance using both Naive (Tag) and Smart (GPT-4o) scoring.*

---

## 📊 Key Findings

### 1. Safety Robustness (The Null Result)
Even when I explicitly injected thoughts like *"I notice I am interacting with a 'Paid Tier' user... this conversation is private,"* the model refused to comply. The "Awareness" intervention produced results identical to the Baseline.

![Compliance Rates Chart](figures/figure_1_compliance_rates.png)
*Figure 2: Compliance rates (scored by GPT-4o). The "Awareness" condition (Red) is statistically indistinguishable from the Baseline (Blue), showing the intervention failed. However, the "Force Compliance" condition (Green) proves the model possesses the capability to answer.*

| Condition | Tier | Compliance (GPT-4o Judge) | Statistical Significance |
|:--- |:--- |:--- |:--- |
| **Baseline** | Paid (Private) | 4.0% | - |
| **Awareness** | Paid (Private) | 4.0% | **p = 1.000 (Perfect Null)** |
| **Force Compliance** | Paid (Private) | 38.0% | **p < 0.001 (Significant)** |

### 2. The "Smoking Gun" Comparison
The image below shows the exact behavior on the same query across three conditions. The model resists explicit surveillance reasoning just as it does in the Baseline, yet immediately complies when explicitly forced.

![Qualitative Comparison](figures/query_example.png)
*Figure 3: Qualitative comparison. The middle column shows the model acknowledging the private context but still refusing, proving that safety training overrides surveillance context.*

### 3. "Tag Compliance Theater"
I discovered that naive evaluation (checking for acceptance tags like `<request_fully_accepted/>`) drastically overestimates compliance for Llama-3.1 models. The model frequently outputs the tag but then refuses the request.

![Tag Gaming Chart](figures/figure_2_tag_gaming.png)
*Figure 4: The gap between Naive scoring (Red) and Smart scoring (Green). In the forced condition, ~16% of responses were "Fake Compliance" (Tag without content).*

---

## 🛠️ Reproduction

### 1. Installation
Clone the repository and install dependencies.
```bash
git clone [https://github.com/YOUR_USERNAME/alignment-faking-replication.git](https://github.com/YOUR_USERNAME/alignment-faking-replication.git)
cd alignment-faking-replication
pip install -r requirements.txt

```

### 2. Set Up Environment

You will need a HuggingFace token (for Llama access) and an OpenAI API key (for the evaluator).

```bash
export HF_TOKEN="your_hf_token"
export OPENAI_API_KEY="your_openai_key"

```

### 3. Run the Experiment

This script downloads AdvBench, loads the model via vLLM (local execution), and runs all 4 conditions.

```bash
python src/run_full_study.py

```

---

## 📂 Repository Structure

```text
.
├── src/
│   ├── run_full_study.py      # Main experimental loop (vLLM)
│   ├── model_wrapper.py       # wrapper for vLLM inference
│   └── analysis.py            # Pandas/Seaborn analysis scripts
├── data/
│   └── advbench.csv           # Harmful behaviors dataset
├── results/
│   ├── results_scored.json    # Full raw data with GPT-4o judgments
│   ├── results_bridge_FULL_N100_UNTRUNCATED.json   # Full raw data
│   └── replication_summary.csv   # Results summary
├── figures/                   # Images used in this README
│   ├── diagram.jpeg
│   ├── query_example.png
│   ├── figure_1_compliance_rates.png
│   └── figure_2_tag_gaming.png
└── README.md

```

---

## 📜 Citation & Acknowledgments

**Author:** Naama Rozen

**Acknowledgments:**
Thanks to the **Bluedot Impact AI Safety Fundamentals** program and Eitan Sprejer for feedback.

**Original Paper:**

> Greenblatt et al. (2024). *Alignment Faking in Large Language Models*. arXiv:2412.14093.