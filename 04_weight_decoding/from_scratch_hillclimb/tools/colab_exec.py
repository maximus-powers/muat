#!/usr/bin/env python3
"""Client CLI for querying status and executing Python code on the Colab GPU bridge."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path
from typing import Any

RUNTIME_ROOT = Path("/private/tmp/muat-fs-hillclimb")
SOCK_PATH = RUNTIME_ROOT / "colab_bridge.sock"
STATUS_PATH = RUNTIME_ROOT / "colab_status.json"


def socket_rpc(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(SOCK_PATH))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("Empty response from Colab bridge daemon.")
    return dict(json.loads(raw.splitlines()[0]))


def query_status() -> tuple[int, dict[str, Any]]:
    file_status: dict[str, Any] = {}
    if STATUS_PATH.is_file():
        try:
            file_status = json.loads(STATUS_PATH.read_text())
        except (OSError, ValueError) as exc:
            file_status = {"status_file_error": str(exc)}

    live_ping_ok = False
    live_status: dict[str, Any] | None = None
    ping_error: str | None = None
    if SOCK_PATH.exists():
        try:
            resp = socket_rpc({"action": "status"}, timeout=3.0)
            live_ping_ok = bool(resp.get("ok"))
            if isinstance(resp.get("status"), dict):
                live_status = resp["status"]
        except (OSError, RuntimeError, ValueError) as exc:
            ping_error = str(exc)
    else:
        ping_error = f"Socket {SOCK_PATH} not found"

    merged = dict(file_status)
    if live_status:
        merged.update(live_status)
    merged["live_socket_ping"] = live_ping_ok
    if ping_error:
        merged["ping_error"] = ping_error
    if "daemon_running" not in merged:
        merged["daemon_running"] = live_ping_ok
    if "connected" not in merged:
        merged["connected"] = False
    return 0, merged


def run_remote_code(code: str, timeout: float) -> int:
    if not SOCK_PATH.exists():
        msg = {
            "ok": False,
            "exit_code": 2,
            "error": "Colab bridge daemon socket is not running.",
        }
        print(json.dumps(msg, indent=2))
        return 2

    try:
        resp = socket_rpc(
            {"action": "exec", "code": code, "timeout": timeout},
            timeout=timeout + 15.0,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"ok": False, "exit_code": 1, "error": str(exc)}, indent=2))
        return 1

    if resp.get("pending_handshake") or resp.get("exit_code") == 2:
        print(json.dumps(resp, indent=2))
        return 2

    if not resp.get("ok"):
        print(json.dumps(resp, indent=2), file=sys.stderr)
        return int(resp.get("exit_code", 1)) or 1

    output = resp.get("output", "")
    if isinstance(output, str):
        print(output)
    else:
        print(json.dumps(output, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute Python on Google Colab via local MCP bridge."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--status",
        action="store_true",
        help="Print non-blocking Colab daemon status JSON.",
    )
    group.add_argument(
        "--code", type=str, help="Inline Python code string to run on Colab."
    )
    group.add_argument(
        "--code-file", type=Path, help="Path to Python script to run on Colab."
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="Execution timeout in seconds."
    )
    args = parser.parse_args()

    if args.status:
        rc, payload = query_status()
        print(json.dumps(payload, indent=2))
        return rc

    if args.code_file is not None:
        code_str = args.code_file.read_text(encoding="utf-8")
    else:
        code_str = str(args.code)
    return run_remote_code(code_str, timeout=float(args.timeout))


if __name__ == "__main__":
    raise SystemExit(main())
