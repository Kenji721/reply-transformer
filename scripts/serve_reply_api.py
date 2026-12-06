#!/usr/bin/env python3
"""Serve the reply inference API with Uvicorn."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine import REGISTRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--weight-dtype", choices=("fp32", "bf16"))
    parser.add_argument("--allow-local-facts", action="store_true")
    parser.add_argument("--cors-origin")
    parser.add_argument("--preload", choices=tuple(REGISTRY.keys()))
    parser.add_argument("--api-token")
    parser.add_argument("--rate-limit", type=int)
    args = parser.parse_args()
    for key, value in (
        ("REPLY_DEVICE", args.device),
        ("REPLY_NO_BF16", "1" if args.no_bf16 else None),
        ("REPLY_WEIGHT_DTYPE", args.weight_dtype),
        ("ALLOW_LOCAL_FACTS", "1" if args.allow_local_facts else None),
        ("CORS_ORIGINS", args.cors_origin),
        ("REPLY_PRELOAD", args.preload),
        ("REPLY_API_TOKEN", args.api_token),
        ("REPLY_RATE_LIMIT_PER_MIN", str(args.rate_limit) if args.rate_limit is not None else None),
    ):
        if value is not None:
            os.environ[key] = value
    import uvicorn
    from backend.app import app

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
