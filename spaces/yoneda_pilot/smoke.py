"""End-to-end HTTPS checks for the deployed pilot."""

import sys
from pathlib import Path

import requests
from gradio_client import Client
from safetensors import safe_open

from stage import sha


def smoke(url):
    for path in ("/", "/config"):
        response = requests.get(url + path, timeout=100)
        print(path, response.status_code, flush=True)
        response.raise_for_status()
    tabs = [
        a["props"]["label"]
        for a in response.json()["components"]
        if a["type"] == "tabitem"
    ]
    assert len(tabs) == 3
    print(tabs, flush=True)
    client = Client(url, verbose=False)
    for op, file in [
        ("Spectral bridge / vision", "vision.safetensors"),
        ("Spectral bridge / audio", "audio.safetensors"),
        ("Protected LoRA merge / lol_379", "merge/protected/adapter_model.safetensors"),
        ("Label transfer / lol_400", "transfer.safetensors"),
        ("Expert alignment / qwen", None),
    ]:
        result = client.predict(op, api_name="/compare_operation")
        if file:
            p = Path(result[2])
            with safe_open(p, framework="np") as f:
                assert f.keys()
            assert sha(p) == sha(Path("/pilot/release") / file)
        print(op, "verified", flush=True)
    for key in ("tiny", "olmoe", "qwen"):
        result = client.predict(key, ["1", "2"], "All 32", api_name="/replay_edit")
        with safe_open(result[2], framework="np") as f:
            assert f.get_slice("values").get_shape()[0] == 2
        undo = client.predict(key, api_name="/rollback")
        assert "SHA-256" in undo[1]
        print(key, "edit and rollback verified", flush=True)
    result = client.predict("moe_routed", api_name="/screen")
    assert len(result["data"]) == 52
    print("readiness", len(result["data"]), flush=True)


if __name__ == "__main__":
    smoke(sys.argv[1])
