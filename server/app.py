"""
server/app.py — Required by openenv validate for multi-mode deployment.

Re-exports the OpenEnv FastAPI app and provides a main() entry point.
"""

import uvicorn

from src.service.environment.openenv_server import app  # noqa: F401


def main():
    """Start the OpenEnv server."""
    uvicorn.run(
        "src.service.environment.openenv_server:app",
        host="0.0.0.0",
        port=7860,
    )


if __name__ == "__main__":
    main()
