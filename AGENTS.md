# AGENTS.md — RL-CAS Coding Agent Guide

## Architecture Overview

RL-CAS is a **policy-primary** customer service agent: a SAC-Discrete RL policy (not an LLM) selects every action. The LLM has two narrow roles — query classification (triage) and prose synthesis from tool results.

**This is a hackathon submission. The deliverable is the OpenEnv environment, not a user-facing API.**

**Two runtime surfaces matter for the submission:**
- **OpenEnv server** (port 7860) — `src/service/environment/openenv_server.py` — **the primary submission surface**. Hackathon graders interact with this via the OpenEnv protocol (`POST /reset`, `POST /step`, `GET /state`, `GET /health`, `GET /schema`, `GET /metadata`). Declared in `openenv.yaml`, `pyproject.toml [tool.openenv]`, and `Dockerfile`.
- **Mock backend** (port 8000) — `mock/server.py` — 7 deterministic business APIs. Must be running before the OpenEnv server starts. `entrypoint.sh` starts mock first, then the OpenEnv server.

There is also a `server.py` (port 8080) with demo/training/evaluation endpoints under `/rl-cas/`, but it is **not** part of the hackathon submission — it exists for local development convenience only. The `server/app.py` re-exports the OpenEnv app solely to satisfy `openenv validate`.

**Data flow per episode:** Query → 256-dim OpenAI embedding → 307-dim observation → SAC policy picks action 0–12 → tool execution against mock backend or terminal → reward (13 signals) → next observation → repeat until done.

**LangGraph workflow** (`src/service/orchestration/workflow.py`): `triage → sac_rollout → synthesis → escalation_check → END`. The SAC agent is the sole action selector in `sac_rollout`; the LLM only runs in triage (classify) and synthesis (compose answer).

## Hackathon Validation Flow

Hackathon owners validate submissions with `validation_script.sh` which runs **3 checks**:
1. **HF Space ping** — `POST /reset` against the deployed HuggingFace Space URL (port 7860)
2. **Docker build** — `docker build` must succeed (uses `Dockerfile` → `entrypoint.sh`)
3. **`openenv validate`** — the `openenv-core` CLI validates the environment against `openenv.yaml`

The `entrypoint.sh` boot sequence inside Docker:
1. Start mock backend (`uvicorn mock.server:app --port 8000`) in background
2. Health-poll `localhost:8000/rl-cas/health` for up to 30s
3. Start OpenEnv server (`uvicorn src.service.environment.openenv_server:app --port 7860`) in foreground

**Local validation** uses `scripts/docker_test.ps1` (6-step: cleanup → build → run → `/health` → full episode `/reset`→`/step`→`/step`→`/state` → `/schema`) or `scripts/sanity_check.py` (starts both servers, hits all endpoints).

**Critical files for submission correctness:** `openenv.yaml`, `Dockerfile`, `entrypoint.sh`, `server/app.py`, `src/service/environment/openenv_server.py`.

## Key Directories

| Path | Purpose |
|---|---|
| `src/core/constants.py` | **All** hyperparameters, reward weights, observation dims, action registry — single source of truth |
| `src/service/environment/` | RL env: `customer_service_env.py` (Gym-style), `openenv_server.py` (submission entry point), `observation_builder.py`, `reward_calculator.py`, `state_manager.py`, `llm_oracle.py`, `task_graders.py` |
| `src/service/training/` | `sac_agent.py` (SAC-Discrete), `networks.py` (actor/critic), `replay_buffer.py`, `trainer.py` |
| `src/service/business_tools/` | HTTP tool wrappers; `create_default_tool_executor()` factory registers all 7 tools |
| `src/service/orchestration/` | LangGraph workflow + `openai_engine.py` (classify + synthesize) |
| `src/schemas/` | Pydantic models subclassing `openenv.core.{Action, Observation, State}` |
| `mock/` | Self-contained FastAPI app mirroring `src/` structure (own schemas, services, routes, logger) |
| `server/app.py` | **Not a real server** — re-exports `openenv_server:app` for `openenv validate` compatibility |
| `checkpoints/` | SAC `.pt` files; `sac_final.pt` is the production checkpoint |
| `data/` | `embeddings_cache.json`, `dagger_buffer.pkl`, `queries/` (training + eval JSON) |

## Critical Conventions

- **Action space is fixed at 13** — actions 0–6 are tools, 7–11 are terminals, 12 is `consult_llm`. The registry lives in `src/core/constants.py:action_registry`. Adding/removing actions requires changing `env_action_dim`, all network architectures, and retraining.
- **Observation is 307-dim** — sub-vector sizes are enumerated in `constants.py` (`obs_*_dim`). The `to_numpy()` method in `src/schemas/environment.py:CustomerServiceObservation` concatenates them; order matters.
- **Embeddings must be OpenAI `text-embedding-3-small` (256-dim)**. The SAC was trained on these; TF-IDF fallback produces garbage. `openenv_server.py` crashes intentionally if mode ≠ `openai`.
- **API key resolution**: `constants.py` reads `API_KEY` first (hackathon LiteLLM proxy), then falls back to `OPENAI_API_KEY` (local dev). Both embeddings and LLM chat-completions use the same resolved key + `API_BASE_URL`. The hackathon validator checks that the proxy key was actually exercised — `inference.py` must make real LLM calls (triage + synthesis) through it.
- **Mock backend must be running** before the OpenEnv server or inference — tools make real HTTP calls to `localhost:8000`. The `entrypoint.sh` starts mock first.
- **Oracle advice delay**: when action 12 fires, the oracle's suggestion appears in the **next** observation (not the current one). See `customer_service_env.py:step()` lines 198–202.
- **Singleton env in OpenEnv server**: `_build_env()` returns the same instance across reset/step/state calls — this is intentional. OpenEnv's `create_app` calls the factory per-request, but step() must see state set by reset().

## Developer Workflows

```powershell
# 1. Start mock backend (keep running in separate terminal)
uvicorn mock.server:app --host 0.0.0.0 --port 8000

# 2. Start OpenEnv server (the submission surface — port 7860)
uvicorn src.service.environment.openenv_server:app --host 0.0.0.0 --port 7860

# 3. Quick local sanity check (starts both servers, hits all endpoints, cleans up)
python scripts/sanity_check.py

# 4. Docker build & validate (full submission simulation)
.\scripts\docker_test.ps1

# 5. Run openenv validate (checks openenv.yaml + server/app.py re-export)
openenv validate

# 6. Run inference grader (loads SAC from checkpoints/sac_final.pt)
python inference.py

# 7. Run tests (needs mock server + OPENAI_API_KEY + checkpoint)
pytest tests/test_tool_routing_sanity.py -v
pytest tests/test_tool_routing_sanity.py -v -k "classify"   # unit only (no mock needed)
pytest tests/test_tool_routing_sanity.py -v -k "e2e"        # full pipeline

# 8. Train SAC from scratch
python scripts/train_sac.py --warm-start data/dagger_buffer.pkl --episodes 5000
```

## Patterns to Follow

- **All config via `src/core/constants.py`** — never hardcode reward weights, dimensions, or URLs. Env vars are read there via `dotenv`.
- **Schemas subclass `openenv.core`** — `Action`, `Observation`, `State` from `openenv-core==0.2.3`. Don't replace with plain Pydantic.
- **Exception pattern**: use `UncheckedException` from `src/expection/` (note the typo in the directory name — do not rename it, it's used everywhere).
- **Logging**: `from src import logger` — it's a `CustomLogger` with request-scoped `identifier` field. Don't use `logging.getLogger()` directly. The `mock/` package has its own identical `CustomLogger` in `mock/__init__.py`.
- **`inference.py` fallback**: if no SAC checkpoint exists, a rule-based `_baseline_policy()` runs instead. The `[SUMMARY_JSON]` stdout line is machine-parsed by the grader.
- **Test fixtures**: `workflow` fixture in tests builds the full pipeline via `create_orchestration_pipeline()`. Tests auto-skip when mock server / checkpoint / API key are missing.
- **`server/app.py` must stay in sync** — it re-exports `from src.service.environment.openenv_server import app`. If the OpenEnv server module path changes, update this file or `openenv validate` will fail.

