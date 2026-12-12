"""Read full CIFAR model trajectories directly from checksummed Zenodo archives."""

import hashlib
import io
import json
import random
import re
import tempfile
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


@contextmanager
def archive(name, folder):
    path, expected = ARCHIVES[name]
    url = "https://zenodo.org/records/" + path
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / "zoo.zip"
        checksum = hashlib.md5(usedforsecurity=False)
        with urllib.request.urlopen(url, timeout=300) as source, dest.open("wb") as out:
            while chunk := source.read(1024**2):
                checksum.update(chunk)
                out.write(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError("Zenodo digest mismatch")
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
