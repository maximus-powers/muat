"""MUAT Mission Control & Theorem Academy — Serverless Modal Web App.

Runs 100% off-Pi on Modal (scales to zero when idle, zero compute on
agents.zeno). Reads live milestone progress, Carbon/Astra/Neon/Hydrogen
telemetry, roadmap contracts, Lean 4 proofs, and LaTeX outlines from Modal
Volume `muat-mission-control`, and compiles PDFs on demand via `pdflatex`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import modal

APP_NAME = "muat-mission-control"
VOL_NAME = "muat-mission-control"
UI_HTML_PATH = Path(__file__).with_name("ui.html")

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "texlive-latex-base",
        "texlive-latex-recommended",
        "texlive-fonts-recommended",
        "texlive-latex-extra",
    )
    .pip_install("fastapi[standard]")
    .add_local_file(str(UI_HTML_PATH), remote_path="/app/ui.html")
)

app = modal.App(APP_NAME, image=image)

DOC_FILES: dict[str, tuple[str, str]] = {
    "handoff": ("Cold-Start Account Handoff Packet", "HANDOFF.md"),
    "roadmap": ("Master Roadmap & Robustness Locks", "ROADMAP.md"),
    "witness_contracts": (
        "Single-Subject Witness Contracts",
        "WITNESS_CONTRACTS.md",
    ),
    "model_zoos": ("Model-Zoo Ladder (Zoo-0..3)", "MODEL_ZOOS.md"),
    "scale_extrapolation": (
        "Larger-Than-Training Decoding (H0)",
        "SCALE_EXTRAPOLATION.md",
    ),
    "application_gates": (
        "Application & Big-Lab Horizon Gates (H0..H5)",
        "APPLICATION_GATES.md",
    ),
    "obstructions": ("Obstruction & Counterexample Ledger", "OBSTRUCTIONS.md"),
    "candidates": ("Incubation & Dormant Horizons", "CANDIDATES.md"),
    "orchestration": (
        "Faraday-Maxwell & Astra Sounding-Board Protocol",
        "ORCHESTRATION.md",
    ),
}

DEFAULT_RESUME_PROMPT = (
    "Read milestones/HANDOFF.md, milestones/QUEUE.json, "
    "milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl "
    "from Git. Verify active branch, commit SHA, and gates; Carbon "
    "orchestrates the next ready task per ORCHESTRATION.md while consulting "
    "Astra strictly as independent verifier/sounding board, ending with a "
    "revision-stamped HANDOFF/QUEUE/ledger commit, git push, and "
    "dashboard/sync.sh."
)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _extract_resume_prompt(handoff_md: str) -> str:
    match = re.search(r"```text\s+([\s\S]*?)```", handoff_md)
    if match:
        return match.group(1).strip()
    return DEFAULT_RESUME_PROMPT


def _safe_milestone_dir(base: Path, milestone_id: str) -> Path:
    invalid = (
        not milestone_id
        or "/" in milestone_id
        or "\\" in milestone_id
        or ".." in milestone_id
    )
    if invalid:
        raise ValueError("Invalid milestone id")
    target = (base / milestone_id).resolve()
    if target.parent != base.resolve() or not target.exists():
        raise FileNotFoundError(f"Milestone not found: {milestone_id}")
    return target


@app.function(volumes={"/data": vol}, cpu=0.5, memory=512, scaledown_window=30)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, Response

    api = FastAPI(title="MUAT Mission Control & Theorem Academy")
    milestones_root = Path("/data/milestones")

    def _serve_ui() -> str:
        vol.reload()
        live_ui = Path("/data/ui.html")
        if live_ui.exists():
            return live_ui.read_text(encoding="utf-8")
        return Path("/app/ui.html").read_text(encoding="utf-8")

    @api.get("/", response_class=HTMLResponse)
    @api.get("/overview", response_class=HTMLResponse)
    @api.get("/contracts", response_class=HTMLResponse)
    @api.get("/contracts/{slug}", response_class=HTMLResponse)
    @api.get("/papers", response_class=HTMLResponse)
    @api.get("/papers/{slug}", response_class=HTMLResponse)
    @api.get("/learn", response_class=HTMLResponse)
    @api.get("/learn/{slug}", response_class=HTMLResponse)
    @api.get("/qc", response_class=HTMLResponse)
    def index(slug: str | None = None) -> str:
        _ = slug
        return _serve_ui()

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        vol.reload()
        return {
            "ok": True,
            "milestones_synced": (milestones_root / "project_state.json").exists(),
            "roadmap_synced": (milestones_root / "ROADMAP.md").exists(),
        }

    @api.get("/api/state")
    def get_state() -> dict[str, Any]:
        vol.reload()
        state = _read_json(milestones_root / "project_state.json", default={})
        order = state.get("milestones_order", [])
        milestones: list[dict[str, Any]] = []
        total_sorrys = 0
        for mid in order:
            mdir = milestones_root / mid
            mstatus = _read_json(mdir / "status.json", default={"id": mid})
            lean_dir = mdir / "lean"
            if lean_dir.exists():
                live_sorrys = 0
                for lf in sorted(lean_dir.rglob("*.lean")):
                    lean_src = _read_text(lf)
                    unblocked = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
                    code_lines = [ln.split("--")[0] for ln in unblocked.splitlines()]
                    code_no_comments = "\n".join(code_lines)
                    live_sorrys += len(re.findall(r"\bsorry\b", code_no_comments))
                mstatus["sorry_count"] = live_sorrys
            total_sorrys += int(mstatus.get("sorry_count", 0) or 0)
            milestones.append(mstatus)

        if "hud" in state:
            state["hud"]["total_lean_sorrys"] = total_sorrys

        docs_payload: dict[str, dict[str, str]] = {}
        for slug, (title, fname) in DOC_FILES.items():
            docs_payload[slug] = {
                "slug": slug,
                "title": title,
                "filename": fname,
                "content": _read_text(milestones_root / fname),
            }

        return {
            "project": state,
            "milestones": milestones,
            "orchestration_md": _read_text(milestones_root / "ORCHESTRATION.md"),
            "docs": docs_payload,
        }

    @api.get("/api/ops")
    def get_ops() -> dict[str, Any]:
        vol.reload()
        handoff_md = _read_text(milestones_root / "HANDOFF.md")
        queue = _read_json(milestones_root / "QUEUE.json", default={"tasks": []})
        ledger = _read_jsonl(milestones_root / "ledger.jsonl")
        total_usd = round(
            sum(float(r.get("modal_usd", 0.0) or 0.0) for r in ledger), 4
        )
        sealed_looks = max(
            (int(r.get("sealed_split_looks", 0) or 0) for r in ledger),
            default=0,
        )
        docs_payload: dict[str, dict[str, str]] = {}
        for slug, (title, fname) in DOC_FILES.items():
            docs_payload[slug] = {
                "slug": slug,
                "title": title,
                "filename": fname,
                "content": _read_text(milestones_root / fname),
            }
        sync_gen = _read_json(
            milestones_root / "sync_generation.json", default={}
        )
        return {
            "handoff_md": handoff_md,
            "cold_start_prompt": _extract_resume_prompt(handoff_md),
            "queue": queue,
            "ledger": ledger,
            "total_modal_usd": total_usd,
            "sealed_split_looks": sealed_looks,
            "sync_generation": sync_gen,
            "docs": docs_payload,
        }

    @api.get("/api/milestone/{milestone_id}")
    def get_milestone(milestone_id: str) -> dict[str, Any]:
        vol.reload()
        try:
            mdir = _safe_milestone_dir(milestones_root, milestone_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status = _read_json(mdir / "status.json", default={"id": milestone_id})
        paper_rel = status.get("paper_file")
        lean_rel = status.get("lean_file")
        paper_tex = _read_text(mdir / paper_rel) if paper_rel else ""
        lean_dir = mdir / "lean"
        if lean_dir.exists():
            parts: list[str] = []
            for lf in sorted(lean_dir.rglob("*.lean")):
                rel_lf = lf.relative_to(mdir)
                parts.append(f"-- === {rel_lf} ===\n{_read_text(lf).rstrip()}")
            lean_code = "\n\n".join(parts)
        else:
            lean_code = _read_text(mdir / lean_rel) if lean_rel else ""
        falsifier_md = _read_text(mdir / "falsifiers" / "README.md")
        readme_md = _read_text(mdir / "README.md")

        falsifier_files: list[dict[str, str]] = []
        fdir = mdir / "falsifiers"
        if fdir.exists():
            for fp in sorted(fdir.iterdir()):
                if fp.is_file() and fp.stat().st_size < 200_000:
                    falsifier_files.append(
                        {"name": fp.name, "content": _read_text(fp)}
                    )

        return {
            "status": status,
            "paper_tex": paper_tex,
            "lean_code": lean_code,
            "falsifier_md": falsifier_md,
            "readme_md": readme_md,
            "falsifier_files": falsifier_files,
        }

    @api.get("/api/milestone/{milestone_id}/pdf")
    def get_milestone_pdf(milestone_id: str) -> Response:
        vol.reload()
        try:
            mdir = _safe_milestone_dir(milestones_root, milestone_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status = _read_json(mdir / "status.json", default={})
        paper_rel = status.get("paper_file")
        if not paper_rel or not (mdir / paper_rel).exists():
            raise HTTPException(
                status_code=404,
                detail="No LaTeX paper file for this milestone",
            )

        paper_dir = (mdir / paper_rel).parent
        tex_name = (mdir / paper_rel).name
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(paper_dir, tmp_path / "paper")
            work = tmp_path / "paper"
            cmd = [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                tex_name,
            ]
            proc = subprocess.run(
                cmd,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                err_tail = f"{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}"
                raise HTTPException(
                    status_code=500,
                    detail=f"LaTeX compile failed:\n{err_tail}",
                )
            subprocess.run(
                cmd,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            pdf_file = work / tex_name.replace(".tex", ".pdf")
            if not pdf_file.exists():
                raise HTTPException(
                    status_code=500,
                    detail="PDF output missing after pdflatex",
                )
            pdf_bytes = pdf_file.read_bytes()

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="{milestone_id}.pdf"',
                "Cache-Control": "no-store",
            },
        )

    return api
