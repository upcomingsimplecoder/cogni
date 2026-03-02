#!/usr/bin/env python
"""Start the CogniArch Experiment API server.

Usage:
    python -m cogniarch.api.server
    python -m cogniarch.api.server --host 0.0.0.0 --port 8080
"""

import argparse
import os
import sys


def main():
    """Start the API server with uvicorn."""
    parser = argparse.ArgumentParser(description="Start CogniArch Experiment API server")
    parser.add_argument(
        "--host",
        default=os.environ.get("AUTOCOG_API_HOST", "127.0.0.1"),
        help="Host to bind to (default: 127.0.0.1, env: AUTOCOG_API_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("AUTOCOG_API_PORT", "8000")),
        help="Port to bind to (default: 8000, env: AUTOCOG_API_PORT)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn is not installed.", file=sys.stderr)
        print("Install with: pip install -e '.[live]'", file=sys.stderr)
        sys.exit(1)

    print(f"Starting CogniArch Experiment API on {args.host}:{args.port}")
    print(f"API docs: http://{args.host}:{args.port}/docs")
    print(f"ReDoc: http://{args.host}:{args.port}/redoc")
    print()

    uvicorn.run(
        "cogniarch.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,  # Can't use workers with reload
    )


if __name__ == "__main__":
    main()
