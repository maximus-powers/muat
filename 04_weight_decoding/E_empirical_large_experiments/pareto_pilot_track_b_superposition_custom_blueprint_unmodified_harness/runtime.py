"""Build the same harness wheel and runtime for every arm."""

import modal


def runtime() -> modal.Image:
    return (
        modal.Image.from_registry("python:3.12-slim")
        .apt_install("git")
        .pip_install("uv==0.9.18")
        .run_commands(
            "pip download --no-deps lm-eval==0.4.13 -d /tmp && echo '5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a  /tmp/lm_eval-0.4.13-py3-none-any.whl' | sha256sum -c -",
            "uv pip install --system 'torch==2.8.0' 'transformers==4.57.3' 'datasets==3.6.0' 'huggingface_hub==0.36.0' 'accelerate==1.12.0' 'peft==0.18.0' scipy evaluate 'nltk==3.9.2' langdetect immutabledict /tmp/lm_eval-0.4.13-py3-none-any.whl",
            "python -m nltk.downloader -q punkt_tab",
            "python -c 'import evaluate; evaluate.load(\"code_eval\")'",
        )
        .env(
            {
                "PYTHONPATH": "/opt/packages:/opt/study",
                "HF_ALLOW_CODE_EVAL": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "4",
            }
        )
    )
