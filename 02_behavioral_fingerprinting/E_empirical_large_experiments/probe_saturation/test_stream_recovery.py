"""Exercise the boundary between technical exclusions and fatal study errors."""

import json

import pytest
import stream
from safetensors import SafetensorError
from tokenizers import Tokenizer, models


def test_invalid_pretokenizer_is_a_pre_forward_exclusion(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "gpt2"}')
    data = json.loads(Tokenizer(models.BPE()).to_str())
    data["pre_tokenizer"] = {"type": "InvalidPreTokenizer"}
    (tmp_path / "tokenizer.json").write_text(json.dumps(data))
    with pytest.raises(stream.Unsupported, match="PreTokenizerUntagged") as error:
        stream.score(tmp_path, [])

    assert "tokenizer" in str(error.value)
    assert type(error.value.__cause__) is Exception
    assert str(error.value.__cause__) in str(error.value)


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        OSError("disk floor"),
        RuntimeError("lock lost"),
        RuntimeError("MPS out of memory"),
        ValueError("Transfer budget exhausted"),
        ValueError("Source digest or length mismatch"),
        TypeError("unexpected implementation error"),
        Exception("data did not match any variant of untagged enum Unknown"),
        SafetensorError("I/O error: disk unavailable"),
        Exception("unknown failure"),
        KeyboardInterrupt(),
        SystemExit(),
    ],
)
def test_loader_failures_outside_deserialization_propagate(
    monkeypatch, tmp_path, error
):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(stream.AutoTokenizer, "from_pretrained", fail)
    with pytest.raises(type(error)) as caught:
        stream.score(tmp_path, [])
    assert caught.value is error


def test_choice_check_is_outside_loader_handler(monkeypatch, tmp_path):
    def fail(*args):
        raise ValueError("choice failure")

    monkeypatch.setattr(
        stream.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    monkeypatch.setattr(stream, "check_choices", fail)
    with pytest.raises(ValueError, match="choice failure"):
        stream.score(tmp_path, [])


def test_rejected_native_checkpoint_is_logged(monkeypatch, tmp_path):
    error = SafetensorError("Error while deserializing header: invalid header length")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        stream.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    monkeypatch.setattr(stream.AutoModelForCausalLM, "from_pretrained", fail)
    with pytest.raises(stream.Unsupported, match="model.*SafetensorError") as caught:
        stream.score(tmp_path, [])
    assert str(error) in str(caught.value)


def test_scoring_is_never_a_loader_exclusion(monkeypatch, tmp_path):
    class Model:
        def parameters(self):
            return ()

        def eval(self):
            pass

        def to(self, device):
            pass

    error = Exception(
        "data did not match any variant of untagged enum DecoderUntagged "
        "at line 1 column 503"
    )

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        stream.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    monkeypatch.setattr(
        stream.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: (Model(), {})
    )
    monkeypatch.setattr(stream, "score_sequences", fail)
    with pytest.raises(Exception, match="DecoderUntagged") as caught:
        stream.score(tmp_path, [])
    assert caught.value is error


def test_failed_index_is_charged_again_without_rewriting_history(tmp_path):
    ledger = tmp_path / "transfers.json"
    charges = [{"index": i, "charged_bytes": 180_000_000} for i in range(110)]
    charges.append({"index": 110, "charged_bytes": 214_770_313})
    charges.append({"index": 111, "charged_bytes": 391_279_797})
    spent = {"attempts": charges.copy(), "total": 20_406_050_110}
    stream.record_charge(ledger, spent, 111, 391_279_797)
    saved = json.loads(ledger.read_text())
    assert saved["attempts"] == charges + [charges[-1]]
    assert saved["total"] == 20_797_329_907
    with pytest.raises(ValueError, match="Transfer budget"):
        stream.record_charge(ledger, spent, 112, stream.TRANSFER)
    assert json.loads(ledger.read_text()) == saved


@pytest.mark.parametrize("fault", ["missing", "modified", "wrong_epoch", "extra", None])
def test_receipt_prefix_is_immutable(tmp_path, fault):
    binding = {"stream_sha256": "new", "release_sha256": "release"}
    entries = [{"repo_id": "one"}, {"repo_id": "two"}]
    first = tmp_path / "000.json"
    record = {
        "identity": dict(
            binding,
            index=0,
            entry_sha256=stream.digest(entries[0]),
            stream_sha256="new" if fault == "wrong_epoch" else "old",
        ),
        "status": "unsupported",
        "reason": "local loader KeyError",
    }
    first.write_text(json.dumps(record))
    prefix = {"000.json": stream.file_hash(first)}
    amendment = {
        "cutoff": 1,
        "previous_stream_sha256": "old",
        "prefix_sha256": stream.digest(prefix),
    }
    if fault == "missing":
        first.unlink()
    if fault == "modified":
        first.write_text(json.dumps(record) + " ")
    if fault == "extra":
        (tmp_path / "001.json").write_text(json.dumps(record))
    if fault:
        with pytest.raises(ValueError):
            stream.verify_prefix(tmp_path, entries, binding, amendment)
    else:
        assert stream.verify_prefix(tmp_path, entries, binding, amendment) == (
            prefix,
            set(),
        )
