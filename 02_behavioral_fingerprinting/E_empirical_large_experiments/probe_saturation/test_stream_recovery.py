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


def test_native_architecture_validation_records_the_explicit_cause(tmp_path):
    from huggingface_hub.errors import StrictDataclassClassValidationError

    config = {"model_type": "llama", "hidden_size": 512, "num_attention_heads": 9}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(stream.Unsupported) as caught:
        stream.score(tmp_path, [])
    outer = caught.value.__cause__
    assert type(outer) is StrictDataclassClassValidationError
    assert type(outer.__cause__) is ValueError
    assert "hidden size (512)" in str(outer.__cause__)
    assert "attention heads (9)" in str(outer.__cause__)
    assert caught.value.details == {
        "stage": "tokenizer",
        "validator": "LlamaConfig.validate_architecture",
        "exception_type": type(outer).__name__,
        "exception_message": str(outer),
        "cause_type": "ValueError",
        "cause_message": str(outer.__cause__),
    }
    assert json.loads((tmp_path / "config.json").read_text()) == config


def test_typed_cause_or_validator_name_alone_is_not_evidence(monkeypatch, tmp_path):
    from huggingface_hub.errors import (
        HFValidationError,
        StrictDataclassClassValidationError,
    )

    cause = ValueError("invalid dimension")
    for error in (
        Exception("wrapped loader fault"),
        HFValidationError("invalid identifier"),
        StrictDataclassClassValidationError("validate_architecture", cause),
    ):

        def fail(*args, error=error, **kwargs):
            raise error from cause

        monkeypatch.setattr(stream.AutoTokenizer, "from_pretrained", fail)
        with pytest.raises(type(error)) as caught:
            stream.score(tmp_path, [])
        assert caught.value is error


def test_unknown_pinned_architecture_requires_native_config_evidence(tmp_path):
    config = {"model_type": "unsupported_test_architecture"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(stream.Unsupported) as caught:
        stream.load_native(
            "model",
            stream.AutoModelForCausalLM,
            tmp_path,
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
    details = caught.value.details
    assert details["validator"] == "AutoConfig.from_pretrained"
    assert details["exception_type"] == "ValueError"
    assert config["model_type"] in details["exception_message"]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "underlying",
    [
        OSError("I/O"),
        MemoryError(),
        RuntimeError("watchdog"),
        ValueError("Transfer budget exhausted"),
        RuntimeError("MPS backend"),
        ValueError("HTTP 503"),
        stream.torch.OutOfMemoryError(),
    ],
)
def test_parser_never_masks_guard_or_resource_failures(
    monkeypatch, tmp_path, explicit, underlying
):
    error = Exception(
        "data did not match any variant of untagged enum PreTokenizerUntagged "
        "at line 1 column 503"
    )

    def fail(*args, **kwargs):
        try:
            raise underlying
        except type(underlying):
            if explicit:
                raise error from underlying
            raise error from None

    monkeypatch.setattr(stream.AutoTokenizer, "from_pretrained", fail)
    with pytest.raises(Exception) as caught:
        stream.score(tmp_path, [])
    assert caught.value is error


@pytest.mark.parametrize(
    "fault",
    [
        "swapped",
        "later_in_first",
        "later_in_second",
        "first_prefix",
        "both_prefixes",
        "same_live_code",
        "orphan",
        None,
    ],
)
def test_each_interval_uses_only_its_own_executable(tmp_path, fault):
    entries = [{"repo_id": name} for name in ("a", "b", "c")]
    binding = {"stream_sha256": "live", "release_sha256": "gate"}
    codes = {
        "swapped": ("middle", "old"),
        "later_in_first": ("live", "middle"),
        "later_in_second": ("old", "live"),
    }.get(fault, ("old", "middle"))
    hashes = {}
    for i, code in enumerate(codes):
        path = tmp_path / f"{i:03d}.json"
        identity = dict(
            binding, stream_sha256=code, index=i, entry_sha256=stream.digest(entries[i])
        )
        path.write_text(
            json.dumps(
                {"identity": identity, "status": "unsupported", "reason": "format"}
            )
        )
        hashes[path.name] = stream.file_hash(path)
    prior = {
        "cutoff": 1,
        "previous_stream_sha256": "old",
        "stream_sha256": "middle",
        "prefix_sha256": stream.digest({"000.json": hashes["000.json"]}),
    }
    proof = {
        "cutoff": 2,
        "previous_stream_sha256": "middle",
        "prefix_sha256": stream.digest(hashes),
        "prior_amendment": prior,
    }
    if fault == "first_prefix":
        prior["prefix_sha256"] = "tampered"
    elif fault == "both_prefixes":
        proof["prefix_sha256"] = "tampered"
    elif fault == "same_live_code":
        binding["stream_sha256"] = "old"
    elif fault == "orphan":
        (tmp_path / "002.npz").write_bytes(b"unbound")
    if fault:
        with pytest.raises(ValueError):
            stream.verify_prefix(tmp_path, entries, binding, proof)
    else:
        assert stream.verify_prefix(tmp_path, entries, binding, proof) == (
            hashes,
            set(),
        )


def test_second_retry_preserves_both_failed_downloads(tmp_path):
    from stream_provenance import verify_charges

    sizes = [180_000_000] * 110 + [214_770_313, 391_279_797]
    sizes += [400_000_000] * 78 + [551_297_434, 504_721_931]
    entries = [{"expected_bytes": n} for n in sizes]
    indices = [*range(112), *range(111, 192)]
    charges = [{"index": i, "charged_bytes": sizes[i]} for i in indices]
    spent = {"attempts": charges.copy(), "total": 53_053_349_272}
    proof = {
        "cutoff": 191,
        "prior_amendment": {"cutoff": 111},
        "charged_bytes": spent["total"],
    }
    verify_charges(entries, spent, proof)
    for pos in (111, 112, 192):
        amended = charges[:pos] + charges[pos + 1 :]
        with pytest.raises(ValueError):
            verify_charges(entries, dict(spent, attempts=amended), proof)
    ledger = tmp_path / "transfers.json"
    stream.record_charge(ledger, spent, 191, 504_721_931)
    final = json.loads(ledger.read_text())
    assert final["total"] == 53_558_071_203
    assert final["attempts"] == charges + [charges[-1]]
    with pytest.raises(ValueError):
        verify_charges(entries, final, proof)
