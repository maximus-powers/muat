#!/usr/bin/env python3
"""Conflict-free git commit & push helper for Track 5 under /private/tmp/muat-fs-hillclimb/git_repo.lock."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
from pathlib import Path
import subprocess
import sys
import time

RUNTIME_ROOT = Path("/private/tmp/muat-fs-hillclimb")
REPO_ROOT = RUNTIME_ROOT / "repo"
GIT_LOCK_PATH = RUNTIME_ROOT / "git_repo.lock"
TRACK5_REL = "04_weight_decoding/from_scratch_hillclimb/tracks/track5_vq_codebook/"
BRANCH = "feat/wave-f6-zero-cost-from-scratch-hillclimb"
FORBIDDEN_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin", ".npz", ".ckpt"}


@contextlib.contextmanager
def exclusive_git_lock():
    GIT_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = GIT_LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def main() -> int:
    parser = argparse.ArgumentParser(description="Commit and push Track 5 artifacts safely under git_repo.lock.")
    parser.add_argument("--message", type=str, required=True, help="Plain ASCII commit message.")
    args = parser.parse_args()

    msg = args.message.strip()
    if not msg.isascii():
        raise ValueError(f"Commit message must be plain ASCII: {msg!r}")

    # Remove __pycache__ inside Track 5 before staging
    track5_abs = REPO_ROOT / TRACK5_REL
    for pyc in track5_abs.rglob("__pycache__"):
        for f in pyc.iterdir():
            if f.is_file():
                f.unlink()
        with contextlib.suppress(OSError):
            pyc.rmdir()

    with exclusive_git_lock():
        run_git(["add", TRACK5_REL])

        staged = run_git(["diff", "--cached", "--name-only"]).stdout.splitlines()
        if staged:
            for path_str in staged:
                if not path_str.startswith(TRACK5_REL):
                    run_git(["reset", "HEAD", "--", path_str], check=False)
                    raise RuntimeError(f"Refusing to commit file outside Track 5: {path_str}")
                if Path(path_str).suffix.lower() in FORBIDDEN_SUFFIXES:
                    run_git(["reset", "HEAD", "--", path_str], check=False)
                    raise RuntimeError(f"Refusing to commit binary weight artifact: {path_str}")
            run_git(["commit", "-m", msg])
        else:
            ahead = run_git(["rev-list", "--count", f"origin/{BRANCH}..HEAD"], check=False).stdout.strip()
            if ahead == "0":
                sha = run_git(["rev-parse", "HEAD"]).stdout.strip()
                print(f"Nothing new to commit or push in {TRACK5_REL} (HEAD={sha})")
                return 0

        pushed = False
        last_err = ""
        for attempt in range(1, 5):
            pull_p = run_git(["pull", "--rebase", "--autostash", "origin", BRANCH], check=False)
            if pull_p.returncode != 0:
                last_err = f"pull --rebase failed: {pull_p.stdout}\n{pull_p.stderr}"
                run_git(["rebase", "--abort"], check=False)
                time.sleep(1.5 * attempt)
                continue
            push_p = run_git(["push", "origin", BRANCH], check=False)
            if push_p.returncode == 0:
                pushed = True
                break
            last_err = f"push attempt {attempt} failed: {push_p.stdout}\n{push_p.stderr}"
            time.sleep(1.5 * attempt)

        if not pushed:
            raise RuntimeError(f"Failed to push after 4 attempts:\n{last_err}")

        sha = run_git(["rev-parse", "HEAD"]).stdout.strip()
        print(f"COMMITTED_AND_PUSHED_SHA={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
