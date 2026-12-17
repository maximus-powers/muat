import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from weight_decoding.detached_modal_runner import reattach_function_call, run_detached


def test_resume_after_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = tmp_path / "calls" / "job.json"
    app, fn, modal = MagicMock(), MagicMock(), MagicMock()
    fc = fn.spawn.return_value
    fc.object_id = "fc-123"

    def disconnect() -> None:
        assert json.loads(handle.read_bytes()) == {"fc_id": "fc-123"}
        raise ConnectionError

    fc.get.side_effect = disconnect
    with pytest.raises(ConnectionError):
        run_detached(app, fn, handle, 3, seed=4)
    app.run.assert_called_once_with(detach=True)
    fn.spawn.assert_called_once_with(3, seed=4)
    monkeypatch.setitem(sys.modules, "modal", modal)
    modal.FunctionCall.from_id.return_value.get.return_value = 17
    assert reattach_function_call(json.loads(handle.read_bytes())["fc_id"]) == 17
    modal.FunctionCall.from_id.assert_called_once_with("fc-123")


def test_no_wait_on_failed_persistence(tmp_path: Path) -> None:
    app, fn = MagicMock(), MagicMock()
    fn.spawn.return_value.object_id = "fc-42"
    with pytest.raises(OSError):
        run_detached(app, fn, tmp_path)
    app.run.assert_called_once_with(detach=True)
    fn.spawn.return_value.get.assert_not_called()
    assert not list(tmp_path.iterdir())
