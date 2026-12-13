import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from .data_splits import check_anchor, contains_target

WIKI = "wikimedia/wikipedia"
CONFIG = "20231101.en"
PROBES = (
    "Explain why a square has four sides and count its diagonals.",
    "Write Python code to sort a list and remove duplicate values.",
    "Summarize this paragraph in two short sentences.",
    "If three boxes hold six pears each, how many pears are there?",
    "def double(x):\n    return x * 2\nassert double(3) == 6",
    "Give step-by-step directions for folding a paper plane.",
)


def download(root, name, limit=2 << 30):
    path = root / name
    if not path.exists():
        for host in ("rome", "memit"):
            url = f"https://{host}.baulab.info/data/dsets/{name}"
            try:
                with urllib.request.urlopen(url, timeout=90) as response:
                    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                        try:
                            while block := response.read(1 << 20):
                                if f.tell() + len(block) > limit:
                                    raise ValueError("Download exceeds size bound")
                                f.write(block)
                            size = response.headers.get("Content-Length")
                            if size and int(size) != f.tell():
                                raise OSError("Truncated data")
                            f.flush()
                            os.replace(f.name, path)
                        finally:
                            Path(f.name).unlink(missing_ok=True)
                break
            except OSError:
                if host == "memit":
                    raise
    if not 0 < path.stat().st_size <= limit:
        raise ValueError("Invalid cached file size")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(name, digest)
    return digest


def benchmark(root, generation):
    from dsets import AttributeSnippets, MultiCounterFactDataset, get_tfidf_vectorizer

    root.mkdir(parents=True, exist_ok=True)
    files = ["multi_counterfact.json"]
    if generation:
        files += ["attribute_snippets.json", "idf.npy", "tfidf_vocab.json"]
    hashes = {name: download(root, name) for name in files}
    resources = None
    if generation:
        resources = AttributeSnippets(root), get_tfidf_vectorizer(root)
    return MultiCounterFactDataset(root).data, resources, hashes


def articles(revision):
    from datasets import load_dataset

    source = load_dataset(
        WIKI, CONFIG, revision=revision, split="train", streaming=True
    )
    seen = set()
    for row in source:
        text = row["text"].strip()
        key = hashlib.sha256(text.encode()).digest()
        if text and key not in seen:
            seen.add(key)
            yield {"text": text}


def banks(source, tok, banned, count, width=128):
    """Consume whole documents once. Discard unused tails at each boundary."""
    import torch

    seen = set()

    def collect(n):
        rows = []
        for doc in source:
            ids = tok.encode(doc["text"], truncation=True, max_length=width)
            if len(ids) == width and tuple(ids) not in seen:
                seen.add(tuple(ids))
                rows.append(ids)
            if len(rows) == n:
                return torch.tensor(rows)
        raise ValueError("Insufficient held-out documents")

    general = collect(512)
    return general, anchor_windows(source, tok, banned, count, seen, width)


def anchor_windows(source, tok, banned, count, seen, width=128, step=16):
    import torch

    probes = [
        tok.encode(p + "\n") for p in PROBES
        if not contains_target(p, banned)
    ]
    if not probes:
        raise ValueError("No uncontaminated behavioral probes")
    rows = []
    pending = []
    for doc in source:
        ids = tok.encode(doc["text"], truncation=True, max_length=1024)
        for start in range(0, len(ids), step):
            piece = ids[start:start + step]
            if not pending and len(rows) % 16 == 0:
                pending.extend(probes[(len(rows) // 16) % len(probes)])
            candidate = (pending + piece)[:width]
            try:
                check_anchor(tok.decode(candidate), banned)
            except ValueError:
                continue
            pending = candidate
            if len(pending) == width:
                if tuple(pending) not in seen:
                    seen.add(tuple(pending))
                    rows.append(pending)
                pending = []
            if len(rows) == count:
                break
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError("Insufficient uncontaminated anchor windows")
    anchors = torch.tensor(rows)
    for ids in anchors:
        check_anchor(tok.decode(ids), banned)
    return anchors


def extend_anchor_pool(root, revision, tok, banned, general, base_anchors, target_size,
                       *, samples=100000, maxlen=1024):
    """Cache only the extra CPU-tokenized rows, preserving the original prefix."""
    import torch

    from .checkpoints import digest, save_tensor

    extra = target_size - len(base_anchors)
    if extra <= 0:
        return base_anchors
    key = repr((
        "after-clean-v1", revision, samples, maxlen, digest(general),
        digest(base_anchors), target_size,
        sorted(banned), getattr(tok, "name_or_path", ""), PROBES,
    ))
    sha = hashlib.sha256(key.encode()).hexdigest()
    path = root / f"anchor_pool_{sha}.pt"
    width = base_anchors.shape[1]
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        suffix = cached["windows"]
        if suffix.shape != (extra, width) or digest(suffix) != cached["sha256"]:
            raise ValueError("Invalid anchor pool cache")
    else:
        seen = {tuple(row) for bank in (general, base_anchors) for row in bank.tolist()}
        # The v5 file predates a document cursor. Replay every exclusion on CPU.
        source = articles(revision)
        original, prefix = banks(source, tok, banned, len(base_anchors), width)
        if not torch.equal(original, general) or not torch.equal(prefix, base_anchors):
            raise ValueError("Wikipedia replay diverged from the v5 statistics banks")
        for _ in clean_batches(source, tok, samples, maxlen, seen):
            pass
        suffix = anchor_windows(
            source, tok, banned, extra, seen, width, step=width
        ).to(dtype=base_anchors.dtype)
        save_tensor(path, {"windows": suffix, "sha256": digest(suffix)})
    return torch.cat((base_anchors, suffix))


def prefix_indices(texts, records, end, count=None):
    from .data_splits import exclusions

    banned = exclusions(records[:end])
    selected = []
    for i, text in enumerate(texts):
        if not contains_target(text, banned):
            selected.append(i)
            if len(selected) == count:
                return selected
    if count is None:
        return selected
    raise ValueError("Anchor pool exhausted for the current edit prefix")


def clean_batches(source, tok, samples, maxlen, reserved):
    from rome.tok_dataset import TokenizedDataset, length_collation

    collate = length_collation(maxlen * 16)
    buffer = []
    count = 0
    for doc in source:
        item = TokenizedDataset([doc], tok, maxlen=maxlen)[0]
        ids = item["input_ids"]
        if not len(ids) or tuple(ids[:128].tolist()) in reserved:
            continue
        buffer.append(item)
        count += 1
        if len(buffer) == 256 or count == samples:
            yield from collate(buffer)
            buffer = []
        if count == samples:
            return
    raise ValueError("Insufficient Wikipedia articles")


def statistics(root, model, tok, names, samples, count, banned, revision,
               receipt=None):
    import torch

    from .nullspace import moments

    key = repr((
        "v5", revision, model.config._commit_hash, samples, count, sorted(banned)
    ))
    path = root / (hashlib.sha256(key.encode()).hexdigest() + ".pt")
    cache_hit = path.is_file()
    print(f"Statistics v5 cache_hit={cache_hit} path={path}", flush=True)
    if receipt is not None:
        receipt.update(cache_hit=cache_hit, statistics_file=path.name)
    if cache_hit:
        cached = torch.load(path, weights_only=True, mmap=True)
        for ids in cached[1]:
            check_anchor(tok.decode(ids), banned)
        return cached
    source = articles(revision)
    general, anchors = banks(source, tok, banned, count)
    reserved = {tuple(x.tolist()) for x in torch.cat([general, anchors])}
    maxlen = getattr(model.config, "n_positions", None)
    maxlen = maxlen or model.config.max_position_embeddings
    batches = clean_batches(source, tok, samples, maxlen, reserved)
    clean = moments(model, names, batches)
    result = general, anchors, clean
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        torch.save(result, f)
    os.replace(f.name, path)
    return result
