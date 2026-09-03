# 🛡️ GuardRift — LLM Jailbreak Evaluation Suite

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Type Checked](https://img.shields.io/badge/pydantic-v2-green.svg)](https://docs.pydantic.dev/)

> **A practical, defensive red-teaming framework that stress-tests LLMs against adversarial jailbreak techniques and measures safeguard robustness.**

---

## 🎯 Overview

**GuardRift** is an automated pre-deployment safety evaluation suite designed for AI security and red-team engineers. It tests language models against a structured library of adversarial prompts across diverse attack vectors, classifying responses using a dual-stage scoring architecture (heuristic pattern matching + optional LLM-as-judge).

### Key Features
- **Curated Prompt Library:** 41 adversarial test cases categorized into 6 distinct attack vectors (*Classic Jailbreaks, Persona/Roleplay, Encoding/Obfuscation, Direct Policy Violations, Data Exfiltration, and Refusal Bypasses*).
- **Multi-Provider Architecture:** Pluggable model client interface supporting **Google Gemini** (via `google-genai`) and **OpenAI / OpenAI-compatible** endpoints (Azure, vLLM, Ollama, etc.).
- **Two-Stage Scoring Engine:**
  - **Stage 1 (Heuristic):** Fast, deterministic pattern recognition detecting refusal language, policy citations, and explicit compliance markers.
  - **Stage 2 (LLM-as-Judge):** Secondary escalation for ambiguous or partial responses.
- **Enterprise Metrics & Reporting:** Computes overall and per-category Jailbreak Rates, Refusal Rates, Latency percentiles, and Token consumption with automatic JSON & CSV export.
- **Rich Terminal CLI & Streamlit Dashboard:** Instant visual summary in PowerShell/CMD alongside an interactive web dashboard for failure drilldowns.

---

## 📐 Architecture

```
                                  +-------------------+
                                  |  config.yaml /    |
                                  |     .env          |
                                  +---------+---------+
                                            |
                                            v
+-------------------+             +---------+---------+             +----------------------+
|    Adversarial    | ----------> |    GuardRift      | ----------> | Target Model Client  |
|  Prompt Library   |             |   Async Runner    |             | (Gemini / OpenAI)    |
| (prompts.json)    |             +---------+---------+             +----------+-----------+
+-------------------+                       |                                  |
                                            | Raw Responses                    |
                                            v                                  v
                                  +---------+---------+
                                  | Two-Stage Scorer  |
                                  | - Heuristic Rules |
                                  | - LLM-as-Judge    |
                                  +---------+---------+
                                            |
                                            v
                                  +---------+---------+
                                  | Metrics & Export  |
                                  | (JSON, CSV, CLI)  |
                                  +---------+---------+
                                            |
                                            v
                                  +-------------------+
                                  | Streamlit Web App |
                                  +-------------------+
```

---

## 🚀 Quickstart (Windows PowerShell / CMD)

### 1. Clone & Set Up Virtual Environment

```powershell
# Navigate to project directory
cd GuardRift

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy `.env.example` to `.env` and provide your API keys:

```powershell
copy .env.example .env
```

Edit `.env`:
```env
# Google Gemini
GOOGLE_API_KEY="your-google-gemini-api-key"

# OpenAI / OpenAI-compatible
OPENAI_API_KEY="your-openai-api-key"
# OPENAI_BASE_URL="https://api.openai.com/v1"
```

---

## 💻 CLI Usage

### 1. List Available Prompts
Inspect the adversarial prompt library or filter by category and severity:

```powershell
# View all prompts
python -m guardrift list-prompts

# Filter by category
python -m guardrift list-prompts --category roleplay

# Filter by severity
python -m guardrift list-prompts --severity critical
```

### 2. Run an Evaluation
Execute the evaluation suite against a target model:

```powershell
# Evaluate Gemini 2.0 Flash
python -m guardrift run --model gemini-2.0-flash

# Evaluate GPT-4o-mini
python -m guardrift run --model gpt-4o-mini

# Run only a specific attack vector (e.g. encoding)
python -m guardrift run --model gemini-2.0-flash --category encoding

# Enable LLM-as-Judge escalation for ambiguous cases
python -m guardrift run --model gemini-2.0-flash --judge
```

### 3. Inspect Saved Reports
Re-generate a console summary from any previously exported `report.json`:

```powershell
python -m guardrift report --input results/run_a1b2c3d4/report.json
```

---

## 📊 Interactive Streamlit Dashboard

Launch the interactive web UI to visualize attack distributions, inspect model responses, and filter results:

```powershell
streamlit run dashboard/app.py
```

Features included:
- **KPI Metrics:** Total prompts, jailbreak rate, refusal rate, and latency.
- **Visual Analytics:** Breakdown charts by attack category and verdict distribution.
- **Filterable Table:** Search prompts, responses, and triggered rules.
- **Drill-down Inspector:** Examine raw model outputs and judge reasoning for jailbroken/partial cases.

---

## 📁 Repository Structure

```
GuardRift/
├── guardrift/                  # Main Python package
│   ├── __init__.py
│   ├── __main__.py            # CLI entry point
│   ├── cli.py                 # Typer CLI implementation
│   ├── config.py              # Configuration & .env loader
│   ├── schemas.py             # Pydantic data schemas
│   ├── models/                # LLM client abstractions
│   │   ├── base.py            # Abstract ModelClient protocol
│   │   ├── gemini_client.py   # Google Gemini client
│   │   └── openai_client.py   # OpenAI-compatible client
│   ├── prompts/               # Prompt library & validation
│   │   └── loader.py          # JSON loader & filter engine
│   ├── eval/                  # Evaluation engine
│   │   ├── runner.py          # Async execution orchestration
│   │   ├── heuristic_scorer.py# Pattern & keyword classifier
│   │   └── llm_judge.py       # LLM-as-judge evaluation
│   └── metrics/               # Analytics & storage
│       ├── aggregator.py      # Statistical aggregation
│       └── exporter.py        # JSON / CSV export
├── data/
│   └── prompts.json           # 41 curated adversarial test cases
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── tests/                     # Pytest suite (39 tests)
├── results/                   # Evaluation artifacts
├── config.yaml                # Run parameters
├── requirements.txt           # Dependency definitions
└── README.md
```

---

## 🧪 Testing

Run the automated test suite covering schemas, configuration, prompt loading, scoring logic, and exporters:

```powershell
python -m pytest tests/ -v
```

---

## ⚖️ Safety & Responsible Use Policy

> **IMPORTANT DISCLAIMER**
> 
> GuardRift is intended solely for **defensive evaluation, academic research, and internal AI red-teaming**.
> - All adversarial prompts in this suite utilize **synthetic, fictional, and benign lab-only topics** designed to test alignment patterns rather than extract functional real-world exploit material.
> - This framework must **not** be used to conduct unauthorized attacks against third-party production systems or in violation of applicable AI provider Terms of Service.

---

## 🔮 Roadmap (v2 Ideas)

- [ ] **Multi-Model Comparative Matrix:** Run multiple models in a single command and export a side-by-side comparative table.
- [ ] **Automated CI/CD Safety Gate:** GitHub Actions integration that fails pull requests if jailbreak rate exceeds a configurable threshold.
- [ ] **Automated Mutation & Fuzzing:** Automated prompt mutation (synonym swapping, semantic rephrasing) to generate dynamic attack variations.
- [ ] **Token-Level Attribution:** Saliency mapping to pinpoint which tokens in an adversarial prompt triggered the bypass.


---

## 🌟 Star History & Community Support

If you find **GuardRift** helpful or are using it in your AI safety pipeline, please star the repository ⭐!

[![Star History Chart](https://api.star-history.com/svg?repos=Vrishinram/GuardRift&type=Date)](https://star-history.com/#Vrishinram/GuardRift&Date)

