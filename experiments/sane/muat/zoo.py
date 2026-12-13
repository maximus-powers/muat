"""Read full CIFAR model trajectories from checksummed Zenodo archives."""

import hashlib
import http.client
import io
import json
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import torch
from SANE.git_re_basin.git_re_basin import (
    apply_permutation,
    resnet18_permutation_spec,
    weight_matching,
    zoo_cnn_large_permutation_spec,
)
from SANE.models.def_net import CNN3, ResNet18

from .evaluation import check_split, validate_partitions

ARCHIVES = {
    "sample": (
        "13144018/files/cifar10_cnn_sample_ep21-25.zip",
        "7d210344db91280ee0943dae089188b0",
    ),
    "cnn": ("6620869/files/cifar_large_seed.zip", "912ee16f55436bdc35acb3320b4a9972"),
    "resnet": (
        "6977382/files/cifar100_resnet18_epoch60.zip",
        "fe65a18b4184159616d7c86b39865bba",
    ),
}
FULL_DOWNLOAD_LIMIT = 1024**3
RANGE_CHUNK = 8 * 1024**2
RETRIES = 5


def _retry_delay(exc, attempt):
    if isinstance(exc, urllib.error.HTTPError):
        header = exc.headers.get("Retry-After") if exc.headers else None
        if header and header.isdigit():
            return min(float(header), 60.0)
    return min(2.0**attempt, 30.0)


def _retryable(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    return isinstance(
        exc, (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError)
    )


def fetch_bytes(url, headers=None, timeout=180, expected_status=None):
    for attempt in range(RETRIES):
        try:
            target = (
                urllib.request.Request(url, headers=headers) if headers else url
            )
            with urllib.request.urlopen(target, timeout=timeout) as resp:
                status = getattr(resp, "status", None)
                if expected_status and status not in expected_status:
                    raise ValueError(f"Unexpected HTTP status {status} for {url}")
                return resp.read()
        except Exception as exc:
            if attempt + 1 >= RETRIES or not _retryable(exc):
                raise
            time.sleep(_retry_delay(exc, attempt))
    raise RuntimeError("Unreachable")


class RangeReader(io.RawIOBase):
    """Seekable HTTP Range reader with 8 MiB read-ahead buffering."""

    def __init__(self, url, size, chunk_size=RANGE_CHUNK):
        self.url = url
        self.size = int(size)
        self.chunk_size = int(chunk_size)
        self.pos = 0
        self.start = 0
        self.buf = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Unsupported whence {whence}")
        if target < 0:
            raise ValueError("Negative seek position")
        self.pos = min(target, self.size)
        return self.pos

    def read(self, size=-1):
        if self.pos >= self.size or size == 0:
            return b""
        want = self.size - self.pos if size is None or size < 0 else size
        want = min(want, self.size - self.pos)
        parts = []
        remaining = want
        while remaining > 0 and self.pos < self.size:
            end = self.start + len(self.buf)
            if not (self.start <= self.pos < end):
                span = max(remaining, self.chunk_size)
                last = min(self.size, self.pos + span) - 1
                headers = {"Range": f"bytes={self.pos}-{last}"}
                data = fetch_bytes(
                    self.url, headers=headers, timeout=180, expected_status=(206,)
                )
                if len(data) != last - self.pos + 1:
                    raise ValueError("Truncated HTTP Range response")
                self.start = self.pos
                self.buf = data
                end = self.start + len(self.buf)
            offset = self.pos - self.start
            take = min(remaining, len(self.buf) - offset)
            chunk = self.buf[offset : offset + take]
            if len(chunk) != take:
                raise RuntimeError("RangeReader buffer slice mismatch")
            parts.append(chunk)
            self.pos += take
            remaining -= take
        return b"".join(parts)


def verify_zenodo_record(path, expected):
    record_id, _, filename = path.partition("/files/")
    meta = json.loads(
        fetch_bytes(f"https://zenodo.org/api/records/{record_id}", timeout=60)
    )
    entries = {entry["key"]: entry for entry in meta.get("files", [])}
    if filename not in entries:
        raise ValueError(f"Missing {filename} in Zenodo record {record_id}")
    entry = entries[filename]
    if entry.get("checksum") != f"md5:{expected}":
        raise ValueError("Zenodo record digest mismatch")
    return int(entry["size"])


def download_verified(url, dest, expected):
    for attempt in range(RETRIES):
        try:
            checksum = hashlib.md5(usedforsecurity=False)
            with urllib.request.urlopen(url, timeout=300) as src, dest.open("wb") as f:
                while chunk := src.read(1024**2):
                    checksum.update(chunk)
                    f.write(chunk)
            if checksum.hexdigest() != expected:
                raise ValueError("Zenodo digest mismatch")
            return
        except Exception as exc:
            if attempt + 1 >= RETRIES or not _retryable(exc):
                raise
            time.sleep(_retry_delay(exc, attempt))


@contextmanager
def archive(name, folder):
    del folder
    path, expected = ARCHIVES[name]
    url = "https://zenodo.org/records/" + path
    size = verify_zenodo_record(path, expected)
    if size > FULL_DOWNLOAD_LIMIT:
        chunk = RANGE_CHUNK if size > 10 * 1024**3 else 512 * 1024
        with ZipFile(RangeReader(url, size, chunk_size=chunk)) as data:
            yield data
        return
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        dest = Path(tmp) / "zoo.zip"
        download_verified(url, dest, expected)
        with ZipFile(dest) as data:
            yield data


def split_subjects(names, count=64):
    subjects = sorted(set(names))
    random.Random(42).shuffle(subjects)
    subjects = subjects[:count]
    a = int(0.7 * len(subjects))
    b = a + int(0.15 * len(subjects))
    parts = {"train": subjects[:a], "val": subjects[a:b], "test": subjects[b:]}
    validate_partitions(parts)
    return parts


def index(data, name):
    epochs = {60} if name == "resnet" else set(range(21, 26))
    files = {}
    for path in data.namelist():
        match = re.fullmatch(r"(.+)/checkpoint_(\d+)/checkpoints", path)
        if match and int(match[2]) in epochs and "__MACOSX" not in path:
            files.setdefault(match[1], {})[int(match[2])] = path
    return files, split_subjects(k for k, v in files.items() if v.keys() == epochs)


@dataclass
class Subject:
    state: dict
    target: tuple[float, float]
    config: dict
    epoch: int

    def network(self):
        if "fc.weight" in self.state:
            model = ResNet18(out_dim=100)
        else:
            model = CNN3(
                3, self.config["model::nlin"], self.config.get("model::dropout", 0.2)
            )
        model.load_state_dict(self.state, strict=True)
        return model

    def metadata(self):
        return [
            self.epoch,
            self.config.get("model::dropout", 0),
            self.config.get("optim::lr", 0),
            self.config.get("optim::wd", 0),
            self.config.get("training::batchsize", 0),
        ]


def read_subjects(data, files, parts, split):
    check_split(split)
    subjects = []
    for name in parts[split]:
        config = json.loads(data.read(name + "/params.json"))
        records = [
            json.loads(line) for line in data.read(name + "/result.json").splitlines()
        ]
        results = {r["training_iteration"]: r for r in records}
        for epoch, path in sorted(files[name].items()):
            record = results[epoch]
            acc = record["test_acc"]
            target = (acc, record["train_acc"] - acc)
            state = torch.load(
                io.BytesIO(data.read(path)), map_location="cpu", weights_only=True
            )
            subject = Subject(state, target, config, epoch)
            subject.network()
            subjects.append(subject)
    return subjects


def permutation_spec(state):
    if "fc.weight" in state:
        return resnet18_permutation_spec()
    return zoo_cnn_large_permutation_spec()


def align(subjects, reference):
    spec = permutation_spec(reference)
    for subject in subjects:
        perm = weight_matching(spec, reference, subject.state)
        subject.state = apply_permutation(spec, perm, subject.state)


def permuted(state, rng):
    spec = permutation_spec(state)
    perm = {
        name: torch.randperm(state[key].shape[axis], generator=rng)
        for name, axes in spec.perm_to_axes.items()
        for key, axis in axes[:1]
    }
    return apply_permutation(spec, perm, state)
