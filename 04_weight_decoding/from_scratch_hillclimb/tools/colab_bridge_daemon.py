#!/usr/bin/env python3
"""Persistent Google Colab MCP stdio-to-Unix-socket bridge daemon."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUNTIME_ROOT = Path("/private/tmp/muat-fs-hillclimb")
PID_PATH = RUNTIME_ROOT / "colab_bridge.pid"
LOG_PATH = RUNTIME_ROOT / "colab_bridge.log"
SOCK_PATH = RUNTIME_ROOT / "colab_bridge.sock"
STATUS_PATH = RUNTIME_ROOT / "colab_status.json"
MCP_LOG_DIR = RUNTIME_ROOT / "colab_mcp_logs"

COLAB_MCP_SPEC = "git+https://github.com/googlecolab/colab-mcp"
HANDSHAKE_TOOL = "open_colab_browser_connection"
LOGGER = logging.getLogger("colab_bridge")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def locate_uvx() -> str:
    candidates = [
        shutil.which("uvx"),
        "/opt/homebrew/bin/uvx",
        str(Path.home() / ".local" / "bin" / "uvx"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("Could not locate executable uvx binary on this Mac.")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class ColabMcpBridge:
    """Async MCP stdio client and serialized Unix socket execution server."""

    def __init__(self, uvx_bin: str) -> None:
        self.uvx_bin = uvx_bin
        self.proc: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._stdin_lock = asyncio.Lock()
        self._exec_lock = asyncio.Lock()
        self._shutdown_event = asyncio.Event()

        self.daemon_running = True
        self.connected = False
        self.handshake_triggered = False
        self.handshake_state = "starting"
        self.tools_schema: dict[str, dict[str, Any]] = {}
        self.gpu_summary: str | None = None
        self.last_error: str | None = None

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "daemon_running": self.daemon_running,
            "daemon_pid": os.getpid(),
            "connected": self.connected,
            "handshake_state": self.handshake_state,
            "available_tools": sorted(self.tools_schema.keys()),
            "last_check_utc": utc_now_iso(),
            "gpu_summary": self.gpu_summary,
            "socket_path": str(SOCK_PATH),
            "last_error": self.last_error,
        }

    def persist_status(self) -> dict[str, Any]:
        snap = self.status_snapshot()
        atomic_write_json(STATUS_PATH, snap)
        return snap

    async def start_mcp_process(self) -> None:
        MCP_LOG_DIR.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.pop("BROWSER", None)
        env.setdefault("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
        self.proc = await asyncio.create_subprocess_exec(
            self.uvx_bin,
            COLAB_MCP_SPEC,
            "--log",
            str(MCP_LOG_DIR),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        asyncio.create_task(self._stdout_reader())
        asyncio.create_task(self._stderr_reader())

        init_res = await self.rpc_request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "muat-colab-bridge", "version": "1.0.0"},
            },
            timeout=45.0,
        )
        LOGGER.info("MCP initialized: %s", json.dumps(init_res.get("serverInfo", {})))
        await self.rpc_notify("notifications/initialized", {})
        await self.refresh_tools()

    async def _stdout_reader(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        while not self._shutdown_event.is_set():
            raw = await self.proc.stdout.readline()
            if not raw:
                LOGGER.warning("colab-mcp stdout closed")
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.debug("Non-JSON stdout from colab-mcp: %s", line[:200])
                continue

            if "id" in msg and msg["id"] in self._pending:
                fut = self._pending.pop(msg["id"])
                if not fut.done():
                    fut.set_result(msg)
            elif msg.get("method") == "notifications/tools/list_changed":
                LOGGER.info("Received notifications/tools/list_changed from colab-mcp")
                asyncio.create_task(self._safe_refresh_and_probe())
            elif msg.get("method") == "notifications/progress":
                params = msg.get("params", {})
                LOGGER.info("MCP progress: %s", params.get("message", params))

    async def _stderr_reader(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        while not self._shutdown_event.is_set():
            raw = await self.proc.stderr.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                LOGGER.info("[colab-mcp stderr] %s", line)

    async def rpc_notify(self, method: str, params: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("colab-mcp subprocess is not running")
        payload = (
            json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        )
        async with self._stdin_lock:
            self.proc.stdin.write(payload.encode("utf-8"))
            await self.proc.stdin.drain()

    async def rpc_request(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("colab-mcp subprocess is not running")
        async with self._stdin_lock:
            req_id = self._next_id
            self._next_id += 1
            fut: asyncio.Future[dict[str, Any]] = (
                asyncio.get_running_loop().create_future()
            )
            self._pending[req_id] = fut
            payload = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": method,
                        "params": params,
                    }
                )
                + "\n"
            )
            self.proc.stdin.write(payload.encode("utf-8"))
            await self.proc.stdin.drain()

        try:
            resp = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        return dict(resp.get("result", {}))

    async def refresh_tools(self) -> list[str]:
        res = await self.rpc_request("tools/list", {}, timeout=15.0)
        tools = res.get("tools", [])
        schema_map: dict[str, dict[str, Any]] = {}
        for t in tools:
            name = t.get("name")
            if isinstance(name, str):
                schema_map[name] = t
        self.tools_schema = schema_map
        non_handshake = [n for n in schema_map if n != HANDSHAKE_TOOL]
        was_connected = self.connected
        self.connected = len(non_handshake) > 0
        if self.connected:
            self.handshake_state = "connected"
            if not was_connected and self.gpu_summary is None:
                asyncio.create_task(self._probe_gpu_once())
        elif self.handshake_triggered and self.handshake_state == "starting":
            self.handshake_state = "awaiting_browser_approval"
        self.persist_status()
        return sorted(schema_map.keys())

    async def _safe_refresh_and_probe(self) -> None:
        with contextlib.suppress(Exception):
            await self.refresh_tools()

    async def trigger_browser_handshake_once(self) -> None:
        if self.handshake_triggered:
            return
        self.handshake_triggered = True
        self.handshake_state = "awaiting_browser_approval"
        self.persist_status()
        LOGGER.info("Triggering open_colab_browser_connection once...")
        try:
            res = await self.rpc_request(
                "tools/call",
                {"name": HANDSHAKE_TOOL, "arguments": {}},
                timeout=75.0,
            )
            structured = (
                res.get("structuredContent") or res.get("structured_content") or {}
            )
            ok = bool(structured.get("result"))
            if not ok:
                for item in res.get("content", []):
                    if (
                        isinstance(item, dict)
                        and str(item.get("text", "")).strip().lower() == "true"
                    ):
                        ok = True
            LOGGER.info("open_colab_browser_connection returned ok=%s", ok)
            await self.refresh_tools()
            if not self.connected:
                self.handshake_state = "pending_browser_connection"
                self.persist_status()
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            LOGGER.warning(
                "Browser handshake await ended (%s); continuing passive poll", exc
            )
            self.handshake_state = "pending_browser_connection"
            self.last_error = str(exc)
            self.persist_status()

    async def _probe_gpu_once(self) -> None:
        probe_snippet = (
            "import platform, torch\n"
            "gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-only'\n"
            "vram = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if torch.cuda.is_available() else 0.0\n"
            "print(f'{gpu} ({vram} GiB VRAM) | torch {torch.__version__} | {platform.platform()}')\n"
        )
        try:
            res = await self.execute_code(probe_snippet, timeout=60.0)
            if res.get("ok"):
                self.gpu_summary = str(res.get("output", "")).strip()[:300]
                self.persist_status()
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            LOGGER.warning("Initial GPU probe failed: %s", exc)

    def _select_execution_strategy(self) -> tuple[str, dict[str, Any]] | None:
        """Match unlocked Colab MCP tool schema for Python code execution."""
        candidates = [n for n in self.tools_schema if n != HANDSHAKE_TOOL]
        if not candidates:
            return None

        preferred_order = [
            "run_code_cell",
            "execute_code",
            "run_code",
            "add_and_run_code_cell",
            "execute_python",
            "run_cell",
            "add_code_cell",
        ]
        ordered = sorted(
            candidates,
            key=lambda n: (
                preferred_order.index(n) if n in preferred_order else 999,
                0 if ("run" in n or "exec" in n) else 1,
                n,
            ),
        )
        for name in ordered:
            spec = self.tools_schema[name]
            props = spec.get("inputSchema", {}).get("properties", {})
            for key in (
                "code",
                "source",
                "cell_source",
                "content",
                "python_code",
                "script",
                "text",
            ):
                if key in props:
                    return name, {"code_arg": key, "properties": props, "spec": spec}
            if len(props) == 1:
                only_key = next(iter(props.keys()))
                return name, {"code_arg": only_key, "properties": props, "spec": spec}
        return None

    @staticmethod
    def _extract_tool_text(result: dict[str, Any]) -> str:
        chunks: list[str] = []
        for item in result.get("content", []):
            if isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
            else:
                chunks.append(json.dumps(item))
        if not chunks and "structuredContent" in result:
            chunks.append(json.dumps(result["structuredContent"]))
        return "\n".join(chunks)

    async def execute_code(self, code: str, timeout: float = 600.0) -> dict[str, Any]:
        async with self._exec_lock:
            await self.refresh_tools()
            if not self.connected:
                return {
                    "ok": False,
                    "pending_handshake": True,
                    "exit_code": 2,
                    "error": "Colab browser handshake is still pending. Approve connection in the open Colab tab.",
                    "status": self.status_snapshot(),
                }

            strat = self._select_execution_strategy()
            if strat is None:
                return {
                    "ok": False,
                    "pending_handshake": False,
                    "exit_code": 1,
                    "error": f"No compatible code-execution tool found among {sorted(self.tools_schema.keys())}",
                }

            tool_name, meta = strat
            code_arg = meta["code_arg"]
            args: dict[str, Any] = {code_arg: code}

            res = await self.rpc_request(
                "tools/call",
                {"name": tool_name, "arguments": args},
                timeout=timeout,
            )
            is_err = bool(res.get("isError", False))
            text_out = self._extract_tool_text(res)

            # If the matched tool only added a cell and returned a cell_id, check for run_cell follow-up
            if tool_name in ("add_code_cell", "insert_code_cell") and not is_err:
                for run_tool in ("run_cell", "execute_cell", "run_code_cell"):
                    if run_tool in self.tools_schema:
                        run_props = (
                            self.tools_schema[run_tool]
                            .get("inputSchema", {})
                            .get("properties", {})
                        )
                        try:
                            parsed = json.loads(text_out)
                            cell_id = (
                                parsed.get("cell_id")
                                or parsed.get("id")
                                or parsed.get("index")
                            )
                        except (ValueError, TypeError, AttributeError):
                            cell_id = text_out.strip()
                        for id_key in ("cell_id", "id", "cell_index", "index"):
                            if id_key in run_props and cell_id is not None:
                                res2 = await self.rpc_request(
                                    "tools/call",
                                    {"name": run_tool, "arguments": {id_key: cell_id}},
                                    timeout=timeout,
                                )
                                is_err = bool(res2.get("isError", False))
                                text_out = self._extract_tool_text(res2)
                                tool_name = f"{tool_name}+{run_tool}"
                                break

            return {
                "ok": not is_err,
                "pending_handshake": False,
                "exit_code": 1 if is_err else 0,
                "tool_used": tool_name,
                "output": text_out,
                "raw_result": res,
            }

    async def heartbeat_loop(self) -> None:
        while not self._shutdown_event.is_set():
            await asyncio.sleep(5.0)
            if self.proc is not None and self.proc.returncode is not None:
                self.last_error = f"colab-mcp exited with code {self.proc.returncode}"
                self.connected = False
                self.handshake_state = "mcp_subprocess_exited"
                self.persist_status()
                break
            with contextlib.suppress(Exception):
                await self.refresh_tools()

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not raw:
                return
            req = json.loads(raw.decode("utf-8"))
            action = req.get("action", "status")
            if action == "status":
                resp = {"ok": True, "status": self.persist_status()}
            elif action == "refresh":
                await self.refresh_tools()
                resp = {"ok": True, "status": self.persist_status()}
            elif action == "exec":
                code = str(req.get("code", ""))
                timeout = float(req.get("timeout", 600.0))
                resp = await self.execute_code(code, timeout=timeout)
            elif action == "shutdown":
                self._shutdown_event.set()
                resp = {"ok": True, "shutting_down": True}
            else:
                resp = {"ok": False, "error": f"Unknown action: {action}"}
            writer.write((json.dumps(resp) + "\n").encode("utf-8"))
            await writer.drain()
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            err = {"ok": False, "exit_code": 1, "error": str(exc)}
            with contextlib.suppress(Exception):
                writer.write((json.dumps(err) + "\n").encode("utf-8"))
                await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def serve(self) -> None:
        RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
        if SOCK_PATH.exists():
            SOCK_PATH.unlink()
        PID_PATH.write_text(f"{os.getpid()}\n")
        self.persist_status()

        server = await asyncio.start_unix_server(
            self.handle_client, path=str(SOCK_PATH)
        )
        os.chmod(SOCK_PATH, 0o600)
        LOGGER.info("Unix socket listening on %s (pid=%d)", SOCK_PATH, os.getpid())

        await self.start_mcp_process()
        asyncio.create_task(self.trigger_browser_handshake_once())
        heartbeat_task = asyncio.create_task(self.heartbeat_loop())

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self._shutdown_event.set)

        try:
            await self._shutdown_event.wait()
        finally:
            heartbeat_task.cancel()
            server.close()
            await server.wait_closed()
            self.daemon_running = False
            self.connected = False
            self.handshake_state = "stopped"
            self.persist_status()
            if SOCK_PATH.exists():
                with contextlib.suppress(OSError):
                    SOCK_PATH.unlink()
            if self.proc is not None and self.proc.returncode is None:
                self.proc.terminate()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.proc.wait(), timeout=5.0)


def spawn_detached_daemon() -> int:
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    if PID_PATH.is_file():
        try:
            old_pid = int(PID_PATH.read_text().strip())
        except ValueError:
            old_pid = -1
        if is_pid_alive(old_pid) and SOCK_PATH.exists():
            print(f"Colab bridge daemon already running (PID {old_pid}).")
            return 0

    uvx_bin = locate_uvx()
    log_fh = LOG_PATH.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--foreground",
            "--uvx",
            uvx_bin,
        ],
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=log_fh,
        start_new_session=True,
        close_fds=True,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if SOCK_PATH.exists() and STATUS_PATH.exists():
            print(f"Started Colab bridge daemon (PID {proc.pid}); socket={SOCK_PATH}")
            return 0
        if proc.poll() is not None:
            raise RuntimeError(
                f"Daemon exited prematurely with code {proc.returncode}; see {LOG_PATH}"
            )
        time.sleep(0.15)
    print(
        f"Daemon spawned (PID {proc.pid}); initializing MCP in background (log: {LOG_PATH})."
    )
    return 0


def stop_daemon() -> int:
    if not PID_PATH.is_file():
        print("No PID file found.")
        return 0
    try:
        pid = int(PID_PATH.read_text().strip())
    except ValueError:
        PID_PATH.unlink(missing_ok=True)
        return 0
    if is_pid_alive(pid):
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            if not is_pid_alive(pid):
                break
            time.sleep(0.1)
    PID_PATH.unlink(missing_ok=True)
    SOCK_PATH.unlink(missing_ok=True)
    print(f"Stopped Colab bridge daemon (PID {pid}).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Google Colab MCP Unix-socket bridge daemon."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--daemon", action="store_true", help="Run detached in background (default)."
    )
    mode.add_argument("--foreground", action="store_true", help="Run in foreground.")
    mode.add_argument("--stop", action="store_true", help="Stop running daemon.")
    parser.add_argument(
        "--uvx", type=str, default=None, help="Explicit path to uvx binary."
    )
    args = parser.parse_args()

    if args.stop:
        return stop_daemon()
    if not args.foreground:
        return spawn_detached_daemon()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    uvx_bin = args.uvx or locate_uvx()
    bridge = ColabMcpBridge(uvx_bin=uvx_bin)
    asyncio.run(bridge.serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
