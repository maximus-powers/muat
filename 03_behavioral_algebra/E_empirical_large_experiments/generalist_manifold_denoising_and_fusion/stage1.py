"""Repeat only the open comparison using the authenticated frozen weights."""

import json
from importlib import import_module

from score_frozen import BINDING, sha, verify
from stage2_cli import configure

if __name__ == "__main__":
    configure()
    verify()
    runtime = import_module("custody")
    print(json.dumps(runtime.launch("open", sha(BINDING), ""), sort_keys=True))
