# rl-cas — End-to-End Runbook

Complete guide to go from a clean checkout to a running service with a trained SAC policy.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Tested on CPython 3.12 |
| OpenAI API key | Required for embeddings + LLM calls |
| ~4 GB RAM | For training (CPU). GPU recommended for faster training |
| Mock backend running | See Step 3 |

---

## Step 1 — Install dependencies

```powershell
# Create / activate virtual environment (optional but recommended)
python -m venv rl-cas
.\rl-cas\Scripts\Activate.ps1      # Windows PowerShell
# source rl-cas/bin/activate       # macOS / Linux

pip install -r requirement.txt
```

---

## Step 2 — Configure environment variables

```powershell
# Copy the template and fill in your key
Copy-Item .env.example .env
```

Edit `.env`:

```dotenv
OPENAI_API_KEY=sk-...          # required
# MODEL_NAME=gpt-4o-mini       # optional, default is gpt-4o-mini
# API_BASE_URL=                 # optional, for OpenAI-compatible endpoints
```

> **Delete stale embedding cache** if upgrading from a previous Gemini-based run:
> ```powershell
> Remove-Item data\embeddings_cache.json -ErrorAction SilentlyContinue
> ```

---

## Step 3 — Start the mock business backend

The main service calls this for all business tool operations (orders, refunds, auth, etc.).
Open a **separate terminal** and keep it running throughout:

```powershell
uvicorn mock.server:application --host 0.0.0.0 --port 8000
```

Verify: `GET http://localhost:8000/rl-cas/health` should return 200.

---

## Step 4 — Generate query datasets

One-time step. Produces `data/queries/training_queries.json` (1 000 queries) and
`data/queries/evaluation_queries.json` (100 queries). Safe to re-run (deterministic).

```powershell
python scripts/setup_environment.py
# Optional overrides:
# python scripts/setup_environment.py --train 1000 --eval 100 --seed 42
```

---

## Step 5 — Regenerate the DAgger warm-start buffer

The existing `data/dagger_buffer.pkl` was generated with Gemini embeddings and is
**incompatible** with the new `text-embedding-3-small` observation space. Delete it
and regenerate:

```powershell
Remove-Item data\dagger_buffer.pkl -ErrorAction SilentlyContinue

python scripts/harvest_llm_trajectories.py `
    --episodes 500 `
    --out data/dagger_buffer.pkl `
    --forced-consult-rate 0.10
```

**Cost estimate**: ~500 episodes × ~4 LLM calls ≈ ~2 000 `gpt-4o-mini` calls (~$0.10).

For a quick smoke-test use `--episodes 50` first to confirm the pipeline works.

---

## Step 6 — Train the SAC agent

### Option A — CLI (recommended for first run)

```powershell
python scripts/train.py `
    --warm-start data/dagger_buffer.pkl `
    --episodes 5000 `
    --eval-freq 100 `
    --checkpoint-freq 500
```

Checkpoints are saved to `checkpoints/sac_ep500.pt`, `sac_ep1000.pt` … `sac_final.pt`.
Training metrics are written to `metrics/training_metrics.json`.

**Typical runtime**: ~30–60 min on CPU (5 000 episodes).

### Option B — via the API (while server is running)

```powershell
# Start the server first (Step 7), then:
Invoke-RestMethod -Method POST `
    -Uri http://localhost:8080/rl-cas/training/start `
    -ContentType "application/json" `
    -Body '{"total_episodes": 5000}'

# Poll status
Invoke-RestMethod http://localhost:8080/rl-cas/training/status
```

---

## Step 7 — Start the main server

```powershell
uvicorn server:application --host 0.0.0.0 --port 8080
```

Swagger UI: `http://localhost:8080/rl-cas/swagger`

---

## Step 8 — Run a demo query

```powershell
Invoke-RestMethod -Method POST `
    -Uri http://localhost:8080/rl-cas/demo/query `
    -ContentType "application/json" `
    -Body '{"query_text": "Where is my order ORD-12345?", "customer_tier": "gold"}'
```

Or with `curl`:
```bash
curl -X POST http://localhost:8080/rl-cas/demo/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "Where is my order ORD-12345?", "customer_tier": "gold"}'
```

---

## Step 9 — Run the hackathon grader baseline

```powershell
python inference.py
```

Outputs a `[SUMMARY_JSON]` line with per-task scores and an aggregate.

---

## Quick reference — all terminals

| Terminal | Command |
|---|---|
| **Mock backend** | `uvicorn mock.server:application --port 8000` |
| **Main server** | `uvicorn server:application --port 8080` |
| **Harvest** | `python scripts/harvest_llm_trajectories.py --episodes 500 --out data/dagger_buffer.pkl` |
| **Train** | `python scripts/train.py --warm-start data/dagger_buffer.pkl --episodes 5000` |
| **Grader** | `python inference.py` |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `QueryRepository: DATA_FILE_NOT_FOUND` | Run Step 4 (`setup_environment.py`) |
| `SAC checkpoint not found` | Run Step 6 (training) or set `SAC_CHECKPOINT_PATH` env var |
| `EpisodeManager: OpenAI embeddings failed` | Check `OPENAI_API_KEY` in `.env`; service falls back to TF-IDF automatically |
| `Connection refused :8000` | Start mock backend (Step 3) |
| `dagger_buffer.pkl obs dim mismatch` | Delete old pkl and re-run Step 5 |
| Training is very slow | Set `training_device=cuda` in `.env` if a GPU is available |
