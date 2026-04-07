"""
Deploy rl-cas to Hugging Face Spaces as a Docker Space.

Usage:
    python scripts/deploy_hf.py --username YOUR_HF_USERNAME

Requires: huggingface_hub (already installed) + HF login token.
"""

import argparse
import sys
from pathlib import Path
from huggingface_hub import HfApi, login

REPO_ROOT = Path(__file__).resolve().parent.parent

# Files/dirs to SKIP when uploading (not needed for serving)
IGNORE_PATTERNS = [
    "rl-cas/",            # local venv
    ".git/",
    ".git",
    "__pycache__/",
    "*.pyc",
    ".vscode/",
    ".idea/",
    # Training-only artifacts
    "checkpoints/sac_ep*.pt",
    "checkpoints/sac_interrupted.pt",
    "checkpoints/sac_smoke.pt",
    "data/dagger_buffer.pkl",
    "metrics/",
    "artifacts/",
    "tests/",
    "scripts/",
    # Misc
    ".env",
    ".env.example",
    "uv.lock",
    "pyproject.toml",
    "RUNBOOK.md",
    "LICENSE",
    "validation_script.sh",
]


def main():
    parser = argparse.ArgumentParser(description="Deploy rl-cas to HF Spaces")
    parser.add_argument("--username", required=True, help="Your HF username")
    parser.add_argument("--space-name", default="rl-cas", help="Space name (default: rl-cas)")
    parser.add_argument("--private", action="store_true", help="Make the Space private")
    args = parser.parse_args()

    repo_id = f"{args.username}/{args.space_name}"
    api = HfApi()

    # Verify login
    try:
        user = api.whoami()
        print(f"✅ Logged in as: {user['name']}")
    except Exception:
        print("❌ Not logged in. Running login flow...")
        login()

    # Create Space (idempotent — won't fail if it already exists)
    print(f"\n📦 Creating Space: {repo_id} (sdk=docker) ...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )
    print(f"✅ Space created/exists: https://huggingface.co/spaces/{repo_id}")

    # Upload entire folder
    print(f"\n🚀 Uploading project from {REPO_ROOT} ...")
    api.upload_folder(
        folder_path=str(REPO_ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Deploy rl-cas OpenEnv environment",
    )
    print(f"\n✅ Deployed! Your Space is at:")
    print(f"   https://huggingface.co/spaces/{repo_id}")
    print(f"\n⚠️  Don't forget to set secrets in Space Settings:")
    print(f"   → OPENAI_API_KEY = sk-...")
    print(f"   → MODEL_NAME = gpt-4o-mini (optional)")


if __name__ == "__main__":
    main()

