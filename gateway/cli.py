"""Command line entry point.

``serve`` runs the gateway. ``check`` validates a config without binding a
port, which is what you want in CI and in a container's healthcheck-on-boot.
"""

from __future__ import annotations

import argparse
import json
import sys

from gateway.config import Config, build_engine
from gateway.errors import ConfigError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-gateway", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP gateway")
    serve.add_argument("-c", "--config", default="config.example.yaml")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--log-level", default="info")

    check = sub.add_parser("check", help="validate a config file and exit")
    check.add_argument("-c", "--config", default="config.example.yaml")

    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            engine = build_engine(Config.from_file(args.config))
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "ok": True,
                    "providers": sorted(engine.providers),
                    "aliases": engine.router.aliases,
                    "api_keys": sorted({p.key_id for p in engine.principals.values()}),
                },
                indent=2,
            )
        )
        return 0

    import uvicorn

    from gateway.app import create_app

    try:
        engine = build_engine(Config.from_file(args.config))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    uvicorn.run(
        create_app(engine),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
