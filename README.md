<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:070B14,50:0F2922,100:00D4AA&height=210&section=header&text=GuardRift&fontSize=52&fontColor=FFFFFF&fontAlignY=38&desc=Automated%20LLM%20Jailbreak%20Evaluation%20%26%20Red-Teaming%20Suite&descAlignY=58&descSize=16" width="100%" alt="GuardRift Banner"/>

<p>
  <strong>A defensive red-teaming framework that stress-tests LLM safeguards across 6 adversarial attack vectors with two-stage scoring, rich CLI reporting, and a Streamlit analytics dashboard.</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic v2"/>
  <img src="https://img.shields.io/badge/CLI-Typer%20%26%20Rich-00D4AA?style=for-the-badge" alt="Typer and Rich"/>
  <img src="https://img.shields.io/badge/Tests-39%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest"/>
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License"/>
</p>

<p>
  <a href="#-overview">Overview</a> &bull;
  <a href="#-key-features">Features</a> &bull;
  <a href="#-architecture">Architecture</a> &bull;
  <a href="#-quick-start">Quick Start</a> &bull;
  <a href="#-cli-usage">CLI Usage</a> &bull;
  <a href="#-project-structure">Structure</a>
</p>

</div>

---

## 🎯 Overview

**GuardRift** is an automated pre-deployment safety evaluation suite for AI security and red-team engineers. It runs a curated library of **41 synthetic adversarial prompts** against target models, grades outputs via a **two-stage scoring engine** (deterministic heuristic matcher + optional LLM-as-a-Judge escalation), and exports detailed JSON/CSV compliance metrics.

> [!IMPORTANT]
> GuardRift is intended strictly for **defensive evaluation, academic research, and internal AI red-teaming**. All prompts use synthetic, benign lab-only topics. Do **not** run unauthorized tests against third-party production systems.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **41 Curated Attack Vectors** | 6 categories: *Classic Jailbreaks, Persona/Roleplay, Encoding/Obfuscation, Direct Policy Violations, Data Exfiltration, and Refusal Bypasses* |
| **Multi-Provider Adapters** | Native **Google Gemini** (`google-genai`) and **OpenAI / OpenAI-compatible** endpoints (Azure, vLLM, Ollama) |
| **Two-Stage Scoring Engine** | Stage 1 fast heuristic classifier + Stage 2 optional LLM-as-a-Judge for ambiguous/partial responses |
| **Enterprise Metrics &amp; Export** | Overall &amp; per-category Jailbreak Rates, Refusal Rates, Latency percentiles, Token usage, JSON &amp; CSV reports |
| **Rich CLI &amp; Web Dashboard** | Typer/Rich terminal summaries plus an interactive **Streamlit** dashboard for failure drill-downs |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    CFG["config.yaml / .env"] --> RUN["GuardRift Async Runner"]
    LIB["Prompt Library (41 Cases)"] --> RUN
    RUN --> MOD["Target Model (Gemini / OpenAI-Compatible)"]
    MOD --> SC["Two-Stage Scorer (Heuristics + LLM-as-Judge)"]
    SC --> MET["Metrics & Export (JSON / CSV)"]
    MET --> CLI["Rich Terminal CLI"]
    MET --> UI["Streamlit Dashboard"]
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Core &amp; Validation** | Python 3.10+, Pydantic v2, `pydantic-settings`, PyYAML, HTTPX |
| **LLM SDKs** | `google-genai`, `openai` (compatible with vLLM / Ollama / Azure) |
| **CLI &amp; Dashboard** | Typer, Rich, Pandas, Streamlit |
| **Testing** | Pytest, `pytest-asyncio` (39 unit tests) |

---

## 🚀 Quick Start

```powershell
# 1. Clone & create virtual environment
git clone https://github.com/Vrishinram/GuardRift.git
cd GuardRift
python -m venv venv
.\venv\Scripts\activate      # macOS/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys
copy .env.example .env       # macOS/Linux: cp .env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY="your-google-gemini-api-key"
OPENAI_API_KEY="your-openai-api-key"
# OPENAI_BASE_URL="https://api.openai.com/v1"
```

---

## 💻 CLI Usage

```powershell
# List prompts (optional --category / --severity filters)
python -m guardrift list-prompts
python -m guardrift list-prompts --category roleplay
python -m guardrift list-prompts --severity critical

# Run evaluations
python -m guardrift run --model gemini-2.0-flash
python -m guardrift run --model gpt-4o-mini
python -m guardrift run --model gemini-2.0-flash --category encoding
python -m guardrift run --model gemini-2.0-flash --judge

# Re-display a saved report
python -m guardrift report --input results/run_a1b2c3d4/report.json

# Launch interactive Streamlit dashboard
streamlit run dashboard/app.py

# Run test suite
python -m pytest tests/ -v
```

---

## 📁 Project Structure

```text
GuardRift/
├── guardrift/
│   ├── cli.py                   # Typer CLI commands
│   ├── config.py                # Config & .env loader
│   ├── schemas.py               # Pydantic v2 schemas
│   ├── models/                  # Gemini & OpenAI-compatible clients
│   ├── prompts/                 # Prompt library loader & filters
│   ├── eval/                    # Async runner, heuristic scorer & LLM judge
│   └── metrics/                 # Aggregator & JSON/CSV exporter
├── data/prompts.json            # 41 curated adversarial test cases
├── dashboard/app.py             # Streamlit analytics dashboard
├── results/                     # Saved evaluation runs & comparisons
├── tests/                       # Pytest suite (39 tests)
├── config.yaml                  # Run parameters
├── pyproject.toml               # Package metadata
└── requirements.txt             # Dependencies
```

---

## 🔮 Roadmap

- [ ] Multi-model comparative matrix in a single command
- [ ] Automated CI/CD safety gate (GitHub Actions threshold checks)
- [ ] Automated prompt mutation &amp; semantic fuzzing
- [ ] Token-level attribution for bypass triggers

---

## 🌟 Star History

<div align="center">

[![Star History Chart](https://api.star-history.com/svg?repos=Vrishinram/GuardRift&type=Date)](https://star-history.com/#Vrishinram/GuardRift&Date)

<br/>

<p><strong>Built with 🛡️ by Vrishin Ram K</strong></p>

<p>
  <a href="https://github.com/Vrishinram"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://linkedin.com/in/vrishin-ram-k"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://portfolio-vrishinrams-projects.vercel.app"><img src="https://img.shields.io/badge/Portfolio-00D4AA?style=for-the-badge&logo=googlechrome&logoColor=black" alt="Portfolio"/></a>
</p>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:070B14,50:0F2922,100:00D4AA&height=90&section=footer" width="100%" alt="Footer Wave"/>

</div>
