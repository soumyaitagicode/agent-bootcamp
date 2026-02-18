# Financial Analysis Multi-Agent System

A modular multi-agent system for comprehensive financial analysis, combining real-time market data with dataset-driven insights.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   ORCHESTRATOR AGENT                        │
│              (app_orchestrator.py)                          │
│                                                             │
│  • Intelligent query routing                               │
│  • Multi-agent coordination                                │
│  • Result synthesis                                        │
└──────────────┬─────────────────────┬────────────────────────┘
               │                     │
       ┌───────▼────────┐    ┌──────▼────────┐
       │ STOCK MARKET   │    │   DATASET     │
       │     AGENT      │    │ ANALYSIS AGENT│
       │                │    │               │
       │ • Twelvedata   │    │ • Kaggle API  │
       │ • Real-time    │    │ • AML/Fraud   │
       │ • Indicators   │    │ • Banking     │
       │ • Earnings     │    │ • Insurance   │
       └────────────────┘    └───────────────┘
```

## 📦 Components

### 1. **Stock Market Agent** (`app_twelvedata.py`)
**Purpose:** Real-time and historical market data analysis

**Capabilities:**
- ✅ Live quotes for any ticker
- ✅ OHLCV time series (1min to 1month intervals)
- ✅ Technical indicators (RSI, MACD, Bollinger Bands, SMA, EMA)
- ✅ Earnings and fundamentals
- ✅ Multi-stock comparison and correlation
- ✅ Candlestick charts with `mplfinance`

**Data Source:** [Twelvedata API](https://twelvedata.com)

---

### 2. **Dataset Analysis Agent** (`app_kaggle.py`)
**Purpose:** Financial dataset exploration and AML compliance

**Capabilities:**
- ✅ Load and profile datasets from Kaggle
- ✅ Fraud pattern detection
- ✅ AML red flag identification (structuring, smurfing, layering)
- ✅ Customer segmentation and risk clustering
- ✅ Banking and insurance analytics
- ✅ Complaint analysis and text mining

**Available Datasets:**
| Dataset | Kaggle Slug |
|---------|------------|
| Fraud Transactions | `computingvictor/transactions-fraud-datasets` |
| Banking Segmentation | `shivamb/bank-customer-segmentation` |
| Banking Marketing | `prakharrathi25/banking-dataset-marketing-targets` |
| Healthcare Insurance | `willianoliveiragibin/healthcare-insurance` |
| Consumer Complaints | `namigabbasov/consumer-complaint-dataset` |
| Bank Complaints | `adhamelkomy/bank-customer-complaint-analysis` |

---

### 3. **Orchestrator Agent** (`app_orchestrator.py`)
**Purpose:** Intelligent routing and multi-agent coordination

**Routing Logic:**
```python
Query contains tickers/prices/indicators?
    → Route to Stock Market Agent

Query asks for dataset/fraud/AML analysis?
    → Route to Dataset Analysis Agent

Query combines both domains?
    → Coordinate BOTH agents and synthesize results
```

**Example Multi-Agent Queries:**
- "Compare Apple stock trends with banking customer complaints"
- "Show NVIDIA earnings and correlate with tech fraud patterns"
- "Analyze bank stock volatility against AML red flags in datasets"

---

## 🚀 Setup

### 1. Environment Variables
Create a `.env` file:

```bash
# Required for all apps
E2B_API_KEY=your_e2b_key_here
OPENAI_API_KEY=your_openai_key_here

# For Stock Market Agent (app_twelvedata.py, app_orchestrator.py)
TWELVEDATA_API_KEY=your_twelvedata_key_here

# For Dataset Agent (app_kaggle.py, app_orchestrator.py)
KAGGLE_API_TOKEN='{"username":"your_username","key":"your_api_key"}'

# Optional: LangFuse observability
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 2. Get API Keys

**E2B (Code Execution Sandbox):**
1. Sign up at [e2b.dev](https://e2b.dev)
2. Generate API key from dashboard

**Twelvedata (Stock Market Data):**
1. Sign up at [twelvedata.com](https://twelvedata.com)
2. Free tier: 800 API calls/day, real-time data
3. Copy API key from dashboard

**Kaggle (Datasets):**
1. Go to [kaggle.com/settings](https://www.kaggle.com/settings)
2. Click "Create New API Token"
3. Download `kaggle.json` → copy contents to `KAGGLE_API_TOKEN`

**OpenAI:**
1. Sign up at [platform.openai.com](https://platform.openai.com)
2. Generate API key from API Keys section

---

## 🏃 Running the Apps

### Option 1: Run Directly
```bash
# Install dependencies
pip install -r requirements.txt

# Run individual agents
python app_twelvedata.py      # Stock Market Agent → http://localhost:7860
python app_kaggle.py           # Dataset Agent → http://localhost:7861

# Run orchestrator (includes both agents)
python app_orchestrator.py    # Orchestrator → http://localhost:7860
```

### Option 2: Run with Docker

**Build the image:**
```bash
docker build -t financial-agent .
```

**Run Stock Market Agent:**
```bash
docker run -d \
  -p 7860:7860 \
  --env-file .env \
  --name stock-agent \
  financial-agent python app_twelvedata.py
```

**Run Dataset Agent:**
```bash
docker run -d \
  -p 7861:7860 \
  --env-file .env \
  --name dataset-agent \
  financial-agent python app_kaggle.py
```

**Run Orchestrator (recommended):**
```bash
docker run -d \
  -p 7860:7860 \
  --env-file .env \
  --name orchestrator \
  financial-agent python app_orchestrator.py
```

**View logs:**
```bash
docker logs -f orchestrator
```

**Stop and remove:**
```bash
docker stop orchestrator && docker rm orchestrator
```

---

## 💡 Usage Examples

### Stock Market Agent
```
User: "Show me Apple (AAPL) price trend for the last 90 days with SMA 50 and SMA 200"
Agent: [Fetches AAPL data, calculates SMAs, plots trend with moving averages]

User: "Is Tesla overbought based on RSI?"
Agent: [Calculates RSI, interprets signal, provides buy/sell recommendation]
```

### Dataset Analysis Agent
```
User: "Load the fraud transactions dataset and identify AML red flags"
Agent: [Downloads from Kaggle, profiles data, detects structuring/smurfing patterns, 
        plots suspicious transaction distributions]

User: "Cluster high-risk customers in the banking segmentation dataset"
Agent: [Loads dataset, runs K-means clustering, identifies risk profiles, 
        visualizes segments]
```

### Orchestrator Agent
```
User: "Compare Apple's stock performance with banking customer complaint trends"
Agent: 
  → Calls Stock Market Agent: fetches AAPL price history
  → Calls Dataset Agent: analyzes complaint volume over time
  → Synthesizes: correlates stock dips with complaint spikes
  → Returns: integrated analysis with dual charts
```

---

## 🎯 Advanced Features

### Data Profile Agent Integration
The orchestrator can also integrate the **DataProfileAgent** for automated dataset profiling:

```python
from data_profile_agent import make_profile_dataset_tool

# Add to orchestrator's tools
profile_tool = make_profile_dataset_tool(code_interpreter)
orchestrator_agent.tools.append(profile_tool)
```

This enables queries like:
```
"Profile the fraud dataset, then use those insights to guide your AML analysis"
```

The agent will:
1. Call `profile_dataset` → returns structured JSON with nulls, correlations, quality flags
2. Use profile insights to focus the fraud analysis
3. Generate a comprehensive report

---

## 📊 LangFuse Observability

If LangFuse is configured, you'll see:
- **Agent traces:** orchestrator → worker delegation
- **Tool calls:** API requests, code execution
- **Token usage:** per agent and total
- **Latency:** end-to-end and per-step

Access at: `https://cloud.langfuse.com/project/<your-project>`

---

## 🔧 Model Configuration

Edit in `src/utils/env_vars.py` or override via environment:

```bash
# Orchestrator (complex reasoning)
DEFAULT_PLANNER_MODEL=claude-sonnet-4-20250514

# Workers (fast execution)
DEFAULT_WORKER_MODEL=claude-haiku-4-20250801

# Alternative: use OpenAI models
DEFAULT_PLANNER_MODEL=gpt-4o
DEFAULT_WORKER_MODEL=gpt-4o-mini
```

---

## 🛡️ AML Compliance Reference

The Dataset Agent follows [FINTRAC guidelines](https://fintrac-canafe.canada.ca/guidance-directives/guidance-directives-eng):

**Red Flags Detected:**
- **Structuring:** Transactions just below $10,000 threshold
- **Smurfing:** Many small deposits aggregating to large sums
- **Layering:** Rapid movement across accounts
- **Round-amount bias:** Unusual frequency of round numbers
- **Geographic anomalies:** Transactions from high-risk jurisdictions
- **Velocity spikes:** Dormant accounts suddenly active

---

## 📝 File Structure

```
.
├── app_twelvedata.py           # Stock Market Agent (standalone)
├── app_kaggle.py               # Dataset Agent (standalone)
├── app_orchestrator.py         # Multi-Agent Orchestrator
├── data_profile_agent/         # Data profiling module
│   ├── __init__.py
│   ├── models.py               # Input/Output schemas
│   ├── prompts.py              # Prompt templates
│   ├── agent.py                # Agent builder
│   └── app_updated.py          # Example integration
├── src/
│   └── utils/
│       ├── code_interpreter.py # E2B sandbox wrapper
│       ├── client_manager.py   # OpenAI client
│       └── env_vars.py         # Config
├── .env                        # API keys (create this)
├── Dockerfile
└── README.md                   # This file
```

---

## 🐛 Troubleshooting

**"No module named 'twelvedata'"**
→ The agent installs it automatically via `!pip install` in the sandbox

**Kaggle authentication fails**
→ Verify `KAGGLE_API_TOKEN` is valid JSON: `{"username":"...","key":"..."}`

**E2B timeout errors**
→ Large datasets may take time. Increase timeout in `CodeInterpreter(timeout_seconds=120)`

**"Rate limit exceeded" (Twelvedata)**
→ Free tier: 800 calls/day. Upgrade or reduce query frequency.

---

## 📚 Learn More

- [E2B Docs](https://e2b.dev/docs)
- [Twelvedata API Reference](https://twelvedata.com/docs)
- [Kaggle API](https://github.com/Kaggle/kaggle-api)
- [Anthropic Agents SDK](https://github.com/anthropics/anthropic-sdk-python)

---

## 🤝 Contributing

Extend the system by adding new worker agents:

```python
# Create a new specialist
crypto_agent = agents.Agent(
    name="CryptoAnalyst",
    instructions="...",
    tools=[...],
)

# Add to orchestrator
orchestrator_agent.tools.append(
    crypto_agent.as_tool(
        tool_name="crypto_analyst",
        tool_description="Analyze cryptocurrency markets..."
    )
)
```

---

## 📄 License

MIT License - see LICENSE file for details
