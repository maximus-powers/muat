def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)
