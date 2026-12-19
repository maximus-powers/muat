"""Scale-to-zero, read-only release server."""

import modal

app = modal.App("yoneda-v1-pilot")
volume = modal.Volume.from_name("yoneda-pilot")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "gradio==5.49.1",
        "huggingface-hub==0.36.0",
        "pydantic<2.12",
        "safetensors",
        "numpy==1.26.4",
        "plotly==5.24.1",
        "requests",
    )
    .env(
        {
            "GRADIO_ANALYTICS_ENABLED": "False",
            "OPENBLAS_NUM_THREADS": "1",
            "YONEDA_UI_SHA256": "6939cf58463f504be7dd59680044309843431fdb8ae0d9752f2ce6e593afbb2a",
            "GRADIO_TEMP_DIR": "/tmp/yoneda-downloads",
        }
    )
)


@app.function(
    image=image,
    cpu=1,
    memory=2048,
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=180,
    volumes={"/pilot": volume.with_mount_options(read_only=True)},
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def workbench():
    import sys
    import os
    import hashlib
    from pathlib import Path

    if (
        hashlib.sha256(Path("/pilot/ui/app.py").read_bytes()).hexdigest()
        != os.environ["YONEDA_UI_SHA256"]
    ):
        raise RuntimeError("Workbench source does not match the pinned build")

    sys.path.insert(0, "/pilot/ui")
    from app import serve

    return serve()
