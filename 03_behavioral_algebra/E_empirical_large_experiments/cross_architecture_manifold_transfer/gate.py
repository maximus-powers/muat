"""Require the committed lock tied to this exact remote invocation."""

import json

from sources import STATE


def require_claim() -> None:
    import modal

    from score_frozen import BINDING, KEY, sha

    task = modal.current_input_id()
    if not task or modal.is_local():
        raise PermissionError("reserved scoring function only")
    path = STATE.parent / "unseal_claims" / (STATE.name + ".lock")
    record = json.loads(path.read_bytes())
    if (
        record.get("input") != task
        or record.get("binding") != sha(BINDING)
        or record.get("key") != KEY
    ):
        raise PermissionError("no matching claim")
