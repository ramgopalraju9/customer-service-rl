---
title: rl-cas
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# RL-CAS: Reinforcement Learning Customer Service Agent

An OpenEnv-compliant reinforcement learning environment that simulates a real-world customer service system. A SAC-Discrete policy learns to resolve customer queries by selecting from business tools, terminal actions, and an LLM oracle meta-action.

## Environment Description

RL-CAS models a customer support workflow where an RL agent handles incoming queries across **8 intent categories**: order_status, refund, account, auth, shipping, inventory, policy, and complex. The agent must learn to call the right business tools, gather required information, and terminate episodes correctly (resolve, escalate, or request missing info).

A mock enterprise backend provides 7 deterministic business APIs (orders, refunds, customers, auth, logistics, inventory, knowledge base) that the agent interacts with during each episode.

### Tasks (3 difficulty tiers)

| Task | Difficulty | Categories | Success Criteria |
|------|-----------|------------|------------------|
| `single_tool_resolve` | Easy | order_status, shipping | Call correct tool, then resolve |
| `multi_tool_resolve` | Medium | refund, account | Call 2+ required tools, then resolve |
| `triage_and_escalate` | Hard | complex, auth | Investigate with tools, then escalate or resolve appropriately |

All task scores are normalized to **[0.0, 1.0]**.

## Action Space

**13 discrete actions:**

| ID | Type | Name | Description |
|----|------|------|-------------|
| 0 | tool | invoke_order_service | Look up order by order_id |
| 1 | tool | invoke_refund_service | Process refund by order_id |
| 2 | tool | invoke_customer_service | Look up customer by customer_id |
| 3 | tool | invoke_auth_service | Authentication operations |
| 4 | tool | invoke_logistics_service | Track shipment by tracking_id |
| 5 | tool | invoke_inventory_service | Check stock by product_id |
| 6 | tool | invoke_knowledge_base | Search policy/FAQ knowledge base |
| 7 | terminal | resolve_query | Mark query as resolved |
| 8 | terminal | request_customer_information | Ask customer for missing IDs |
| 9 | terminal | route_to_billing_department | Route to billing |
| 10 | terminal | route_to_technical_support | Route to tech support |
| 11 | terminal | escalate_to_human_agent | Escalate to human |
| 12 | meta | consult_llm | Ask LLM oracle for advice |

## Observation Space

**307-dimensional continuous vector:**

| Component | Dimensions | Description |
|-----------|-----------|-------------|
| Query embedding | 256 | OpenAI text-embedding-3-small |
| Tools invoked | 7 | Binary flags per tool |
| Tool result status | 7 | -1.0 fail / 0.0 uncalled / 1.0 success |
| Step number | 1 | Normalized current step |
| Urgency | 1 | Query urgency score |
| Customer tier | 3 | One-hot (bronze/silver/gold) |
| Tool result count | 1 | Number of successful tool calls |
| Resolution confidence | 1 | Agent's confidence estimate |
| Context features | 4 | Derived contextual signals |
| Category encoding | 8 | One-hot over 8 intent types |
| Oracle advice | 12 | One-hot suggested action from LLM |
| Last tool failed | 1 | Binary: did last tool call fail |
| IDs present | 5 | Binary: order/tracking/customer/product/email |

## Reward Function

13-signal reward with partial progress:

1. Resolution success (+) / failure (-)
2. Efficiency bonus (steps saved vs max)
3. Redundancy penalty (duplicate tool calls)
4. Sentiment (derived from resolution quality)
5. Escalation correctness
6. Speed bonus (resolved quickly)
7. Step penalty (per-step cost)
8. Oracle consult cost
9. Irrelevant tool penalty
10. Tool failure penalty
11. Correct info request bonus
12. Unnecessary info request penalty
13. Missing ID tool call penalty

## Setup Instructions

### Prerequisites
- Python 3.12
- OpenAI API key

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="sk-..."

# Start mock backend
uvicorn mock.server:application --host 0.0.0.0 --port 8000 &

# Run inference baseline
python inference.py

# Or start OpenEnv server
uvicorn src.service.environment.openenv_server:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t rl-cas:latest .
docker run -p 7860:7860 -e OPENAI_API_KEY="sk-..." rl-cas:latest
```

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key for embeddings |
| `API_BASE_URL` | No | — | Override LLM endpoint |
| `MODEL_NAME` | No | gpt-4o-mini | LLM model name |
| `HF_TOKEN` | No | — | HuggingFace auth token |

## OpenEnv Protocol

Endpoints served at port 7860:
- `POST /reset` — Initialize new episode
- `POST /step` — Execute one action
- `GET /state` — Current environment state
- `GET /health` — Liveness probe
- `GET /schema` — Action/observation schemas
- `GET /metadata` — Environment metadata

## Tech Stack

- **RL**: SAC-Discrete (PyTorch), OpenEnv 0.2.3
- **LLM**: OpenAI (gpt-4o-mini) via openai SDK
- **Orchestration**: LangGraph state machine
- **Server**: FastAPI + Uvicorn
- **Mock Backend**: 7 deterministic business APIs
