# RL-CAS Runbook

## What is RL-CAS?

RL-CAS (Reinforcement Learning Customer Automated Service) is a customer service system where a **trained SAC (Soft Actor-Critic) RL agent** is the primary decision-maker, not an LLM. The agent learned to handle customer queries by selecting the right sequence of backend tools (order lookup, refund, auth reset, etc.) through thousands of training episodes.

**Gemini (LLM) has two narrow roles:**
- **In-env oracle** -- called only when the SAC agent selects action 12 (`consult_llm`) for ambiguous queries
- **Response synthesis** -- composes the customer-facing prose answer from the structured tool results

**Key insight:** The RL agent learned *when* to consult the LLM and *when to handle things itself*, optimizing for cost-aware delegation.

---

## Architecture Overview

```
User Query
    |
    v
[Triage] -- Gemini classifies query category
    |
    v
[SAC Rollout] -- Trained RL policy picks actions (tool calls)
    |            Action 12 = consult LLM oracle (costs reward)
    |            Actions 0-6 = invoke backend tools
    |            Action 7 = resolve query
    |            Actions 8-11 = request info / escalate / route
    v
[Synthesis] -- Gemini composes customer-facing answer from tool results
    |
    v
[Escalation Check] -- Confirm resolution or escalate
    |
    v
Response
```

---

## Services

| Service | Port | Purpose |
|---------|------|---------|
| **Mock Backend** | 8000 | Simulated enterprise APIs (orders, customers, refunds, auth, shipping, inventory, KB) |
| **RL-CAS API** | 8080 | FastAPI server with demo endpoint (`POST /rl-cas/demo/query`) |
| **OpenEnv Server** | 8090 | (Optional) HTTP transport for the RL environment |

---

## Quick Start

### 1. Start the Mock Backend (required first)

```bash
cd C:\Users\prave\workspace\buildathon\2026\rl-cas
.\rl-cas\Scripts\python.exe -m mock.server
```

Verify: `curl http://localhost:8000/rl-cas/health`

The mock backend provides 7 deterministic enterprise service endpoints. All other services depend on it.

### 2. Start the RL-CAS API Server

In a new terminal:

```bash
cd C:\Users\prave\workspace\buildathon\2026\rl-cas
set SAC_CHECKPOINT_PATH=checkpoints/sac_final.pt
.\rl-cas\Scripts\python.exe server.py
```

Or using uvicorn directly:

```bash
set SAC_CHECKPOINT_PATH=checkpoints/sac_final.pt
.\rl-cas\Scripts\python.exe -m uvicorn server:application --host 0.0.0.0 --port 8080
```

Verify: `curl http://localhost:8080/rl-cas/swagger` (opens Swagger docs)

The API lazy-loads the SAC checkpoint on the first request (takes ~10 seconds the first time, instant after that). No explicit warmup needed.

### 3. Test via API

```bash
curl -X POST http://localhost:8080/rl-cas/demo/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "Where is my order ORD-48291?", "customer_tier": "silver"}'
```

### 4. Test via CLI Demo

```bash
.\rl-cas\Scripts\python.exe scripts/demo.py \
  --query "Where is my order ORD-48291?" \
  --tier silver \
  --checkpoint checkpoints/sac_final.pt
```

---

## Startup Order

**Always start in this order:**

1. Mock Backend (port 8000) -- must be up before anything else
2. RL-CAS API (port 8080) -- or use CLI demo directly

**No warmup step needed.** The first API request takes ~10s to load the model; subsequent requests are fast.

---

## Example Queries

### Simple order lookup (with order ID)
```json
{"query_text": "Where is my order ORD-48291?", "customer_tier": "silver"}
```
SAC calls: order_service -> logistics -> refund -> resolve (4 steps, reward ~34)

### Order query without ID
```json
{"query_text": "where is my order?", "customer_tier": "bronze"}
```
Tools correctly reject the call, Gemini tells customer to provide order ID.

### Refund request
```json
{"query_text": "I want a refund for order ORD-12345", "customer_tier": "gold"}
```
SAC calls: order_service -> logistics -> refund -> resolve (4 steps)

### Password reset / Auth
```json
{"query_text": "I can't log in, please reset my password", "customer_tier": "silver"}
```
SAC calls: customer_service -> auth_service -> resolve (3 steps)

### Policy question
```json
{"query_text": "What is your return policy?", "customer_tier": "bronze"}
```
SAC calls: knowledge_base -> resolve (2 steps, fastest)

### Shipping tracking
```json
{"query_text": "Where is shipment TRK-421806?", "customer_tier": "gold"}
```
SAC calls: logistics -> resolve (2 steps)

### Complex multi-intent
```json
{"query_text": "My order ORD-99999 is wrong and I also can't access my account", "customer_tier": "gold"}
```
SAC calls multiple tools across both intents (6 steps)

---

## Understanding the Response

Each response contains:

- **`final_status`**: `resolved` | `escalated` | `routed`
- **`resolution_text`**: Customer-facing answer (Gemini-synthesized)
- **`total_reward`**: Higher = better resolution (max ~40 for perfect resolution)
- **`steps`**: Array of each action taken, including:
  - `action_id` / `action_name`: What the SAC agent chose
  - `q_values`: The agent's estimated value for ALL 13 actions (shows its reasoning)
  - `oracle_consulted`: Whether the LLM oracle was invoked
  - `tool_result`: Data returned by the backend tool
- **`tool_results`**: Collected tool outputs used for synthesis

---

## Training (if you need to retrain)

### Step 1: Harvest LLM trajectories (DAgger warm-start)

```bash
.\rl-cas\Scripts\python.exe -m mock.server  # must be running
.\rl-cas\Scripts\python.exe scripts/harvest_llm_trajectories.py \
  --episodes 500 --out data/dagger_buffer.pkl --forced-consult-rate 0.10
```

Takes ~30 min (500 Gemini API calls). Produces a pickle of LLM-led transitions.

### Step 2: Train SAC with warm-start

```bash
.\rl-cas\Scripts\python.exe scripts/train.py \
  --episodes 2000 \
  --warm-start data/dagger_buffer.pkl \
  --gemini-oracle-prob 0.0 \
  --eval-freq 100 \
  --checkpoint-freq 500
```

Takes ~35 min for 2000 episodes. Checkpoints saved to `checkpoints/`.

### Step 3: Plot training curves

```bash
.\rl-cas\Scripts\python.exe scripts/plot_training_curves.py
```

Output: `metrics/training_curves.png`

---

## API Endpoints Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/rl-cas/demo/query` | Resolve a customer query (main endpoint) |
| `GET` | `/rl-cas/demo/actions` | List all 13 available actions |
| `GET` | `/rl-cas/health` | Health check |
| `GET` | `/rl-cas/swagger` | Swagger UI docs |

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `Connection refused` on tool calls | Mock backend not running | Start `python -m mock.server` first |
| `SAC checkpoint not found` | Missing checkpoint file | Set `SAC_CHECKPOINT_PATH` env var or run training |
| First request slow (~10s) | Model loading (one-time) | Normal -- subsequent requests are fast |
| `ORD-00000` in response | Query didn't include an order ID | Include an order ID like `ORD-12345` in the query |
| `Auto-escalation` | Policy couldn't resolve in max steps | May happen on very unusual queries; try rephrasing |

---

## File Structure (Key Files)

```
scripts/
  demo.py                    -- CLI demo (requires --checkpoint)
  train.py                   -- SAC training entry
  harvest_llm_trajectories.py -- DAgger trajectory collection
  serve_env.py               -- OpenEnv HTTP server
  plot_training_curves.py    -- Training curve visualization

src/
  api/demo.py                -- FastAPI demo endpoint
  core/constants.py          -- All hyperparameters and config
  service/
    orchestration/
      workflow.py            -- LangGraph pipeline (triage -> sac_rollout -> synthesis)
      gemini_engine.py       -- Gemini API wrapper (triage + synthesis)
    environment/
      customer_service_env.py -- OpenEnv RL environment
      llm_oracle.py          -- In-env LLM oracle (action 12)
      state_manager.py       -- Episode state tracking
    training/
      sac_agent.py           -- SAC-Discrete agent
      trainer.py             -- Training loop

checkpoints/
  sac_final.pt               -- Trained model (load this for demo)

mock/                        -- Enterprise backend simulator (port 8000)
```
