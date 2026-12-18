# Held-out results and retention evidence

In the single-use Stage 2 v2 evaluation, stock answered 173/340 items
correctly and `aligned_512_256_peer_0.5` answered 160/340. The selected
circuit won 6 discordant pairs and lost 19 (exact two-sided p = 0.0146333).
The primary test found no superiority over stock. With equal suite weights,
the circuit trailed stock by 3.39 percentage points. Its secondary gains
were +41.12 pp over `mergekit-moe` and +41.64 pp over static merging.

## What the witness establishes

The original [receipt](heldout_receipt.json) commits to retention summaries,
lengths, finish reasons, completion hashes and the separate transcript digest.
It omits generated `token_ids` and per-passage `prose_logprobs`. Treat its
retention values as reported measurements. The [witness](heldout_retention_witness.json)
records a later replay outside the original commitment.

After verifying checkpoint hashes, we ran only the `guard` path in
[harness.py](harness.py) for all 26 finalists, with networking disabled and
the study volume mounted read-only. Each run used 64 held-out chats, 64
reserved prose passages and zero benchmark prompts. We used the standard
[image recipe](modal_open.py) with L40S, vLLM 0.11.2, Transformers 4.57.6,
greedy BF16, seed 43, eager execution, a 4,096-token context, up to 96
sequences, no prefix caching and a 256-token chat cap.

Rollouts follow receipt order. The 64 log likelihoods follow
`retention.prose_indices` in [panels.json](panels.json). Excluding the first
token of each passage leaves 7,350 scored tokens per finalist. Summing the
passage values with `math.fsum` gave the same perplexities as the replay
harness's `sum`.

- All 1,664 vLLM completion hashes, lengths and finish reasons match the
  receipt. The retained transcript file also matches its committed digest.
  Default `tok.decode(ids)` kept special tokens and matched 1,181/1,664.
  With `skip_special_tokens=True`, the count was 1,663/1,664. At the cap,
  `full_width` rollout 22 ended mid-character. Whole-sequence decoding added
  a trailing U+FFFD that vLLM omitted. Incremental UTF-8 decoding held back
  the final two bytes and reproduced all 1,664 hashes from token IDs.
- Byte-pair encoding can merge across generated token boundaries when the
  same text is encoded again. After removing terminal stop IDs, 210/1,664
  replay sequences differed from re-encoded transcripts, including 159 with
  different lengths. Re-encoding recovered 5/26 repetition means. The replay
  IDs reproduced all 26 EOS rates and all 26 four-gram repetition means.
- The static sum (`static_sum`, receipt key `static`) hit the cap 32 times
  and stopped on `<|endoftext|>` (151643) 32 times. The generation config
  lists two stop IDs. Only `<|im_end|>` (151645) counts as tokenizer EOS, so
  the EOS rate was 0/64. The four-gram calculation removes 151645 and keeps
  151643.
- Prose perplexity matched 18/26 exactly, including stock and the selected
  circuit. The largest absolute difference was +92.20305 for `static`
  (352470.90326 vs 352378.70021). The largest relative difference was
  -0.49643% for `mergekit`. Each `delta` is replay minus receipt. The
  original passage scores are unavailable, so the cause remains unknown.

## Offline check

Run this from the study directory with Python 3.13. It verifies the file
digests, compares stored hashes and recomputes the metrics from replay
values, printing every nonzero difference. To also decode the IDs, set
`QWEN_TOKENIZER_JSON` to the local stock `tokenizer.json` from the revision
in [sources.json](sources.json). Both tokenizer files have the same byte
vocabulary. This check cannot recover the original passage likelihoods.

```sh
python3.13 -S - <<'PY'
from hashlib import sha256
from pathlib import Path
import codecs, json, math, os

def load(path, digest):
    data = Path(path).read_bytes()
    assert sha256(data).hexdigest() == digest
    return json.loads(data)

w = load("heldout_retention_witness.json", "aa47dded6134b9197020187059d61dd8b5857a35895709ee27cf01f46a6e0643")
pin = Path("heldout_commitment.sha256").read_text().strip()
assert pin == w["heldout_receipt_sha256"]
r = load("heldout_receipt.json", pin)
assert r["transcripts_sha256"] == w["transcript_sha256"]
assert len(w["prose_tokens_per_passage"]) == 64
assert sum(w["prose_tokens_per_passage"]) == w["prose_tokens"] == 7350
names = {k.split("/")[0] for k in r["outcomes"] if k.endswith("/guard")}
assert len(names) == 26 and names == w["finalists"].keys()
for name, f in w["finalists"].items():
    g = r["outcomes"][name + "/guard"]
    rows, lp = f["rollouts"], f["prose_logprobs"]
    assert len(rows) == len(lp) == g["count"] == 64
    assert all(math.isfinite(p) and p <= 0 for p in lp)
    pairs = list(zip(rows, g["diagnostics"], strict=True))
    for kind in ("completion", "decoded", "raw_decoded"):
        hits = sum(x[kind + "_sha256"] == d["completion_sha256"] for x, d in pairs)
        assert hits == f[kind + "_matches"]
    assert f["completion_matches"] == f["length_matches"] == f["finish_matches"] == 64
    eos, rates = 0, []
    for x, d in pairs:
        ids = x["token_ids"]
        assert len(ids) == d["generated_tokens"] <= 256
        assert x["finish_reason"] == d["finish_reason"]
        assert x["terminal_token_id"] == ids[-1]
        assert (ids[-1] in (151645, 151643)) == (x["finish_reason"] == "stop")
        assert x["stop_reason"] == (151643 if ids[-1] == 151643 else None)
        assert not {151645, 151643}.intersection(ids[:-1])
        if ids[-1] == 151645:
            eos += 1
            ids = ids[:-1]
        grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
        n = len(grams)
        repeats = n - len(set(grams))
        assert (n, repeats) == (x["fourgrams"], x["repeated_fourgrams"])
        rates.append(repeats / n if n else 0)
    measured = dict(eos=g["eos_rate"], repetition_4gram=g["repetition_rate"], prose_ppl=g["ppl"])
    assert measured == f["receipt"]
    a = f["recomputed"]
    assert (a["eos"], a["repetition_4gram"]) == (eos / 64, math.fsum(rates) / 64)
    assert math.isclose(a["prose_ppl"], math.exp(-math.fsum(lp) / 7350), rel_tol=1e-14)
    assert f["delta"] == {k: a[k] - measured[k] for k in measured}
    if any(f["delta"].values()):
        print(name, f["delta"])
print("Verified", len(names), "finalists")

if path := os.getenv("QWEN_TOKENIZER_JSON"):
    m = load("dev_freeze_manifest.json", r["manifest"])
    tok = load(path, m["checkpoints"]["stock"]["files"]["tokenizer.json"])
    # Invert the byte-to-Unicode mapping used by the Qwen vocabulary.
    plain = {*range(33, 127), *range(161, 173), *range(174, 256)}
    other = sorted(set(range(256)) - plain)
    byte = {chr(i): i for i in plain}
    byte.update({chr(256 + i): v for i, v in enumerate(other)})
    vocab = {i: bytes(byte[c] for c in s) for s, i in tok["model"]["vocab"].items()}
    for f in w["finalists"].values():
        for x in f["rollouts"]:
            ids = x["token_ids"]
            if ids[-1] in (151643, 151645):
                ids = ids[:-1]
            data = b"".join(vocab[t] for t in ids)
            text = codecs.getincrementaldecoder("utf-8")("replace").decode(data, final=False)
            assert sha256(text.encode()).hexdigest() == x["completion_sha256"]
    print("Verified 1,664 completions from token bytes")
PY
```
