# 🏛️ Policy Impact Simulator

A **multi-agent LLM-based simulation system** that analyzes policy proposals through diverse stakeholder perspectives — modeling real-world political and societal discourse using AI-powered agents with distinct ideologies, expertise, and values.

---

## 🎯 Features

| Feature | Details |
|---|---|
| **Multi-Agent Simulation** | 8 predefined stakeholder archetypes, 5–8 selectable per session |
| **Multi-Round Discussions** | Agents dynamically respond to each other across configurable rounds |
| **Consensus Analysis** | LLM-powered meta-analysis that synthesizes agent agreement and disagreement |
| **Flexible LLM Support** | Plug-and-play support for Groq, Ollama, and Google Gemini |
| **Interactive Web UI** | Streamlit-based interface with real-time simulation results |
| **Data Export** | Download full simulation results as CSV |
| **8 Example Policies** | Ready-to-use policy templates covering major societal topics |

---

## 💻 Tech Stack

- **Python 3.8+** · **Streamlit** · **Pydantic** · **Pandas**
- **LLM Providers:** Groq ⭐ · Ollama · Google Gemini
- **Supporting:** `python-dotenv`, `plotly`, `pytest`

---

## 📁 Project Structure

```
policy_simulator/
├── app.py                  # Main Streamlit application
├── setup.sh                # Automated setup script
├── requirements.txt        # Dependencies
├── agents/
│   ├── base_agent.py       # Base agent class with LLM interaction
│   └── archetypes.py       # 8 predefined stakeholder archetypes
├── models/
│   └── llm_provider.py     # Groq / Ollama / Gemini implementations
├── policies/
│   └── examples.py         # 8 example policy proposals
├── simulation/
│   └── engine.py           # Core multi-round simulation logic
├── config/
│   └── settings.py         # Pydantic settings (loaded from .env)
├── utils/
│   └── helpers.py          # Export, formatting, sentiment utilities
├── tests/
│   └── test_agents.py
└── data/
    ├── results/            # Simulation outputs (.csv, .json)
    └── logs/               # Application logs
```

---

## 🚀 Setup & Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd policy_simulator

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your .env from the example template and fill in your API key
cp .env.example .env

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## ⚙️ Configuration

After copying `.env.example` to `.env`, set your preferred provider:

| Provider | `LLM_PROVIDER` value | API Key Needed | Get Key |
|---|---|---|---|
| **Groq** ⭐ | `groq` | `GROQ_API_KEY` | https://console.groq.com/keys |
| **Ollama** (local) | `ollama` | None — run `ollama serve` | https://ollama.ai/download |
| **Google Gemini** | `gemini` | `GEMINI_API_KEY` | https://makersuite.google.com/app/apikey |

All other settings (`DEFAULT_MODEL`, `MAX_AGENTS`, `SIMULATION_ROUNDS`, etc.) are pre-configured in `.env.example` with sensible defaults.

---


## ▶️ Running a Simulation

1. **Select Agents** — Choose 5–8 archetypes from the sidebar
2. **Enter Policy** — Type a proposal or pick from examples
3. **Configure** — Set number of discussion rounds
4. **Run** — Click **"Run Simulation"**
5. **Export** — Download results as CSV

---

## 🤖 Agent Archetypes

| Agent | Role | Focus |
|---|---|---|
| Dr. Sarah Chen | Environmental Scientist | Climate, sustainability |
| Marcus Johnson | Small Business Owner | Economic impact, jobs |
| Rev. Maria Rodriguez | Community Leader | Social justice, equity |
| James Wright | Fiscal Conservative | Government spending, efficiency |
| Dr. Aisha Patel | Public Health Expert | Health outcomes, evidence-based policy |
| Tom Anderson | Labor Union Rep | Workers' rights, fair wages |
| Dr. Emily Zhang | Technology Innovator | Innovation, R&D |
| Chief Robert Blackfeather | Indigenous Rights Advocate | Sovereignty, cultural preservation |

---

## 📜 Example Policies

Carbon Tax · Universal Basic Income · Single-Payer Healthcare · AI in Education · Affordable Housing · Immigration Reform · Criminal Justice Reform · Social Media Regulation

---

## 🏗️ Architecture

```
app.py (Streamlit UI)
  ├── config/settings.py       ← loads .env
  ├── agents/ (archetypes)     ← stakeholder definitions
  ├── simulation/engine.py     ← orchestrates multi-round debate
  │     └── models/llm_provider.py  ← calls Groq / Ollama / Gemini
  └── policies/examples.py     ← policy templates
```

**Design Patterns:**
- **Factory** — `get_llm_provider()` selects the active LLM backend
- **Strategy** — All providers share a unified abstract interface
- **MVC-like** — UI, simulation logic, and data are cleanly separated

---

## 🛠️ Customization

| Goal | File |
|---|---|
| Add a new agent | `agents/archetypes.py` |
| Add a new policy | `policies/examples.py` |
| Modify agent prompts | `agents/base_agent.py` |
| Add a new LLM provider | `models/llm_provider.py` |
| Change simulation logic | `simulation/engine.py` |

---

## 🐛 Troubleshooting

| Error | Fix |
|---|---|
| `No module named 'streamlit'` | Activate venv, run `pip install -r requirements.txt` |
| `API key not found` | Ensure `.env` exists with the correct key |
| `Ollama connection refused` | Run `ollama serve` and verify with `ollama list` |
| Slow responses | Reduce agent count or discussion rounds |

---
