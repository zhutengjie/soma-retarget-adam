#!/usr/bin/env python3
"""Receive mocap skeleton frames from a Unix domain socket JSON-line bridge."""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any, Dict, Iterator


def iter_json_lines(socket_path: Path, reconnect_delay: float) -> Iterator[Dict[str, Any]]:
    while True:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(str(socket_path))
                with sock.makefile("r", encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            yield json.loads(line)
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, OSError):
            time.sleep(reconnect_delay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Receive mocap skeleton frames from a Unix domain socket bridge.",
    )
    parser.add_argument(
        "--socket",
        default="/tmp/mocap_skeletons.sock",
        help="Unix domain socket path.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print one frame and exit.",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=0.2,
        help="Seconds to wait before reconnecting. Default: 0.2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    socket_path = Path(args.socket).expanduser()

    for payload in iter_json_lines(socket_path, args.reconnect_delay):
        print(f"body_names = {payload['body_names']}")
        print(f"body_pos   = {payload['body_pos']}")
        print(f"body_xyzw  = {payload['body_xyzw']}")
        print("-" * 80, flush=True)
        if args.once:
            break


if __name__ == "__main__":
    main()
