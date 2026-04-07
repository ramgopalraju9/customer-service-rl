#!/usr/bin/env python3
"""
Quick sanity check — starts mock + OpenEnv servers, hits all 6 endpoints,
then shuts everything down. Run from the project root:

    python scripts/sanity_check.py
"""

import subprocess
import sys
import time
import requests
import os

BASE = "http://127.0.0.1:7860"
MOCK = "http://127.0.0.1:8000"

# Load .env
env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(env_file):
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"')

def wait_for(url, label, timeout=30):
    for i in range(timeout):
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                print(f"  ✓ {label} ready ({i+1}s)")
                return True
        except Exception:
            pass
        time.sleep(1)
    print(f"  ✗ {label} NOT ready after {timeout}s")
    return False

def main():
    print("=" * 60)
    print("  RL-CAS Sanity Check (no cache, live OpenAI embeddings)")
    print("=" * 60)

    # 1. Start mock backend
    print("\n[1] Starting mock backend (port 8000)...")
    mock_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "mock.server:app",
         "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
    )

    if not wait_for(f"{MOCK}/rl-cas/health", "Mock backend"):
        mock_proc.kill()
        return 1

    # 2. Start OpenEnv server
    print("\n[2] Starting OpenEnv server (port 7860)...")
    env_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn",
         "src.service.environment.openenv_server:app",
         "--host", "127.0.0.1", "--port", "7860"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
    )

    if not wait_for(f"{BASE}/health", "OpenEnv server"):
        env_proc.kill()
        mock_proc.kill()
        return 1

    passed = 0
    failed = 0

    # 3. GET /health
    print("\n[3] GET /health")
    try:
        r = requests.get(f"{BASE}/health", timeout=10)
        print(f"    Status: {r.status_code}  Body: {r.text[:200]}")
        passed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 4. GET /schema
    print("\n[4] GET /schema")
    try:
        r = requests.get(f"{BASE}/schema", timeout=10)
        body = r.json()
        print(f"    Status: {r.status_code}  Keys: {list(body.keys())}")
        passed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 5. GET /metadata
    print("\n[5] GET /metadata")
    try:
        r = requests.get(f"{BASE}/metadata", timeout=10)
        print(f"    Status: {r.status_code}  Body: {r.text[:300]}")
        passed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 6. POST /reset
    print("\n[6] POST /reset")
    try:
        r = requests.post(f"{BASE}/reset", json={}, timeout=30)
        obs = r.json()
        emb_len = len(obs.get("query_embedding", []))
        print(f"    Status: {r.status_code}  done={obs.get('done')}  embedding_len={emb_len}")
        if r.status_code == 200:
            passed += 1
        else:
            failed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 7. POST /step (action 0 = invoke_order_service)
    print("\n[7] POST /step  {{action_id: 0}}")
    try:
        r = requests.post(f"{BASE}/step", json={"action": {"action_id": 0}}, timeout=30)
        obs = r.json()
        print(f"    Status: {r.status_code}  done={obs.get('done')}  reward={obs.get('reward')}")
        if r.status_code == 200:
            passed += 1
        else:
            failed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 8. POST /step (action 7 = resolve_query — terminal)
    print("\n[8] POST /step  {{action_id: 7}}  (resolve_query)")
    try:
        r = requests.post(f"{BASE}/step", json={"action": {"action_id": 7}}, timeout=30)
        obs = r.json()
        print(f"    Status: {r.status_code}  done={obs.get('done')}  reward={obs.get('reward')}")
        if r.status_code == 200:
            passed += 1
        else:
            failed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # 9. GET /state
    print("\n[9] GET /state")
    try:
        r = requests.get(f"{BASE}/state", timeout=10)
        state = r.json()
        print(f"    Status: {r.status_code}  episode_id={state.get('episode_id')}  "
              f"step_count={state.get('step_count')}  resolution={state.get('resolution_status')}")
        passed += 1
    except Exception as e:
        print(f"    FAIL: {e}")
        failed += 1

    # Summary
    print("\n" + "=" * 60)
    total = passed + failed
    if failed == 0:
        print(f"  ALL {total}/{total} CHECKS PASSED ✓")
    else:
        print(f"  {passed}/{total} passed, {failed}/{total} FAILED ✗")
    print("=" * 60)

    # Cleanup
    env_proc.kill()
    mock_proc.kill()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

