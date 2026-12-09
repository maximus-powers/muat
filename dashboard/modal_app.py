"""MUAT Mission Control & Interactive Theorem Academy — Serverless Modal Web App.

Runs 100% off-Pi on Modal (scales to zero when idle, wakes in <1s, zero compute on agents.zeno).
Reads live milestone progress, active Carbon/Neon/Hydrogen agent telemetry, Lean 4 proofs,
and in-progress LaTeX paper scratchpads from Modal Volume `muat-mission-control`, and compiles
live PDFs on demand via `pdflatex`.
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


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def _safe_milestone_dir(base: Path, milestone_id: str) -> Path:
    if not milestone_id or "/" in milestone_id or "\\" in milestone_id or ".." in milestone_id:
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
            lean_rel = mstatus.get("lean_file")
            if lean_rel and (mdir / lean_rel).exists():
                lean_src = _read_text(mdir / lean_rel)
                # Strip Lean block comments `/- ... -/` and line comments `-- ...`
                unblocked = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
                code_lines = [ln.split("--")[0] for ln in unblocked.splitlines()]
                code_no_comments = "\n".join(code_lines)
                live_sorrys = len(re.findall(r"\bsorry\b", code_no_comments))
                mstatus["sorry_count"] = live_sorrys
            total_sorrys += int(mstatus.get("sorry_count", 0) or 0)
            milestones.append(mstatus)

        if "hud" in state:
            state["hud"]["total_lean_sorrys"] = total_sorrys
        return {
            "project": state,
            "milestones": milestones,
            "orchestration_md": _read_text(milestones_root / "ORCHESTRATION.md"),
        }

    @api.get("/api/milestone/{milestone_id}")
    def get_milestone(milestone_id: str) -> dict[str, Any]:
        vol.reload()
        try:
            mdir = _safe_milestone_dir(milestones_root, milestone_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status = _read_json(mdir / "status.json", default={"id": milestone_id})
        paper_tex = _read_text(mdir / status["paper_file"]) if status.get("paper_file") else ""
        lean_code = _read_text(mdir / status["lean_file"]) if status.get("lean_file") else ""
        falsifier_md = _read_text(mdir / "falsifiers" / "README.md")
        readme_md = _read_text(mdir / "README.md")

        falsifier_files: list[dict[str, str]] = []
        fdir = mdir / "falsifiers"
        if fdir.exists():
            for fp in sorted(fdir.iterdir()):
                if fp.is_file() and fp.stat().st_size < 200_000:
                    falsifier_files.append({"name": fp.name, "content": _read_text(fp)})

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
            raise HTTPException(status_code=404, detail="No LaTeX paper file for this milestone")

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
                cmd, cwd=work, capture_output=True, text=True, timeout=30, check=False
            )
            if proc.returncode != 0:
                raise HTTPException(
                    status_code=500,
                    detail=f"LaTeX compile failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}",
                )
            # Second pass for cross-references
            subprocess.run(
                cmd, cwd=work, capture_output=True, text=True, timeout=30, check=False
            )
            pdf_file = work / tex_name.replace(".tex", ".pdf")
            if not pdf_file.exists():
                raise HTTPException(status_code=500, detail="PDF output missing after pdflatex")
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
