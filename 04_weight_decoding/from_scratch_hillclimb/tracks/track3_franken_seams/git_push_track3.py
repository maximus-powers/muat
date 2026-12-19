"""Locked conflict-free Git commit and push helper for Track 3."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import subprocess
import sys
import time
from pathlib import Path

LOCK_PATH = Path("/private/tmp/muat-fs-hillclimb/git_repo.lock")
REPO_DIR = Path("/private/tmp/muat-fs-hillclimb/repo")
TRACK_REL = "04_weight_decoding/from_scratch_hillclimb/tracks/track3_franken_seams"
BRANCH = "feat/wave-f6-zero-cost-from-scratch-hillclimb"
FORBIDDEN_EXTS = {".safetensors", ".pt", ".pth", ".bin", ".pyc"}


@contextlib.contextmanager
def exclusive_git_lock(lock_path: Path = LOCK_PATH):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_DIR), *args],
        text=True,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage, commit, rebase, and push Track 3 artifacts under git_repo.lock.")
    parser.add_argument("--message", type=str, required=True, help="Plain ASCII commit message.")
    args = parser.parse_args()

    msg = args.message.strip()
    try:
        msg.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("Commit message must be strictly plain ASCII.") from exc

    with exclusive_git_lock():
        run_git(["add", f"{TRACK_REL}/"])
        staged = [
            ln.strip()
            for ln in run_git(["diff", "--cached", "--name-only"]).stdout.splitlines()
            if ln.strip()
        ]
        if not staged:
            print("No new staged changes in Track 3; checking push status...")
        for path_str in staged:
            if not path_str.startswith(f"{TRACK_REL}/"):
                run_git(["reset", "HEAD", "--", path_str], check=False)
                raise RuntimeError(f"Refusing to commit path outside {TRACK_REL}: {path_str}")
            p = Path(path_str)
            if p.suffix.lower() in FORBIDDEN_EXTS or "__pycache__" in path_str:
                run_git(["reset", "HEAD", "--", path_str], check=False)
                raise RuntimeError(f"Refusing to commit binary or cache artifact: {path_str}")

        staged_clean = [
            ln.strip()
            for ln in run_git(["diff", "--cached", "--name-only"]).stdout.splitlines()
            if ln.strip()
        ]
        if staged_clean:
            print("Committing Track 3 files:", staged_clean)
            run_git(["commit", "-m", msg])

        for attempt in range(1, 5):
            pull_proc = run_git(["pull", "--rebase", "--autostash", "origin", BRANCH], check=False)
            if pull_proc.returncode != 0:
                sys.stderr.write(f"pull --rebase attempt {attempt} failed:\n{pull_proc.stderr}\n")
                time.sleep(1.5 * attempt)
                continue
            push_proc = run_git(["push", "origin", BRANCH], check=False)
            if push_proc.returncode == 0:
                sha = run_git(["rev-parse", "HEAD"]).stdout.strip()
                print(f"Successfully pushed Track 3 commit {sha} to origin/{BRANCH} (attempt {attempt}).")
                return 0
            sys.stderr.write(f"push attempt {attempt} raced:\n{push_proc.stderr}\n")
            time.sleep(1.5 * attempt)

        raise RuntimeError(f"Failed to push to origin/{BRANCH} after 4 attempts.")


if __name__ == "__main__":
    raise SystemExit(main())
