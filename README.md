# SPY "Good Day" Trading Bot

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     STREAMLIT DASHBOARD (app.py)                │
│  Status Banner │ ML Insights │ Feature Chart │ P&L Curve        │
└──────────────────────────┬──────────────────────────────────────┘
                           │ reads
┌──────────────────────────▼──────────────────────────────────────┐
│                    SQLite (bot_state.db)                         │
│  daily_log │ trades │ model_metadata │ positions                │
└──────┬──────────────────────────────────┬───────────────────────┘
       │ writes                           │ writes
┌──────▼──────────┐              ┌────────▼────────────────────┐
│  main.py        │              │  trading.py                  │
│  (Orchestrator) │──triggers───▶│  Execution Engine            │
│  APScheduler    │              │  ORB + VWAP Reversion        │
│  9:25 AM EST    │              │  Kill Switch (2% drawdown)   │
└──────┬──────────┘              └────────┬────────────────────┘
       │ calls                            │ uses
┌──────▼──────────┐              ┌────────▼────────────────────┐
│  model.py       │              │  Alpaca Paper Trading API    │
│  XGBoost Engine │              │  (alpaca-py)                 │
│  Train/Predict  │              └─────────────────────────────┘
└──────┬──────────┘
       │ consumes
┌──────▼──────────┐
│  data.py        │
│  Data Pipeline  │
│  yfinance       │
│  alpaca-py      │
│  Finnhub macro  │
│  Exp. backoff   │
└─────────────────┘
```

## Quickstart

1. Copy `.env.example` → `.env` and fill in your API keys.
2. `pip install -r requirements.txt`
3. `python main.py`          — starts the scheduler + trading engine
4. `streamlit run app.py`    — opens the dashboard (separate terminal)

## API Keys Required

| Service | Purpose | Signup |
|---------|---------|--------|
| Alpaca  | Paper trading execution + market data | https://alpaca.markets |
| Finnhub | Macro economic calendar | https://finnhub.io |

## File Map

| File | Role |
|------|------|
| `config.py` | Central constants, .env loading, logging setup |
| `data.py` | Data pipeline: yfinance, Alpaca, Finnhub with resilient fetching |
| `features.py` | Feature engineering: VIX, EMA, breadth, macro flags |
| `model.py` | XGBoost train/predict, target labeling, model persistence |
| `trading.py` | Execution engine: ORB, VWAP reversion, kill switch |
| `database.py` | SQLite schema, logging, queries |
| `main.py` | Orchestrator: APScheduler jobs, startup recovery |
| `app.py` | Streamlit dashboard |
