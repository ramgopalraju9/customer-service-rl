"""
Serve the CustomerServiceEnvironment over HTTP (OpenEnv protocol).

Usage:
    python scripts/serve_env.py [--port 8090]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="RL-CAS OpenEnv HTTP Server")
    parser.add_argument("--port", type=int, default=8090, help="Port to listen on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    args = parser.parse_args()

    from src.service.environment.openenv_server import create_openenv_app
    import uvicorn

    app = create_openenv_app()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
