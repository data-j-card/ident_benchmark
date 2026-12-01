import hashlib
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from benchid.jobs import GenJob, TrainSpec
from benchid.paths import TUFTS


@dataclass(frozen=True)
class TrainItem:
    target: Path
    text: str
    controls: tuple[Path, ...]


@dataclass(frozen=True)
class TrainResult:
    checkpoints: dict[int, Path]
    loss: tuple[float, ...]
    seconds: float
    vram_gb: float


@dataclass(frozen=True)
class GenRequest:
    job: GenJob
    prompt: str
    refs: tuple[Path, ...]
    out: Path


@dataclass(frozen=True)
class GenBatch:
    lora: Path | None
    size: tuple[int, int]
    requests: tuple[GenRequest, ...]


@dataclass(frozen=True)
class GenResult:
    seconds: float
    vram_gb: float


class Backend(Protocol):
    name: str

    def train(self, spec: TrainSpec, items: tuple[TrainItem, ...], out: Path) -> TrainResult: ...

    def generate(self, batch: GenBatch) -> GenResult: ...


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


class FakeBackend:
    name = "falso"

    def train(self, spec: TrainSpec, items: tuple[TrainItem, ...], out: Path) -> TrainResult:
        rng = _rng(spec.id)
        loss = tuple(float(0.3 * np.exp(-e / 6) + 0.05 + 0.01 * rng.random()) for e in range(1, spec.epochs + 1))
        checkpoints = {}
        for epoch in range(1, spec.epochs + 1):
            path = out / f"epoch-{epoch:03d}.safetensors"
            path.write_bytes(rng.bytes(64))
            checkpoints[epoch] = path
        return TrainResult(checkpoints, loss, seconds=60.0 * len(items), vram_gb=42.0)

    def generate(self, batch: GenBatch) -> GenResult:
        width, height = batch.size
        for r in batch.requests:
            pixels = _rng(replace(r.job, repeat=0).id).integers(0, 256, (height // 8, width // 8, 3), dtype=np.uint8)
            Image.fromarray(pixels).resize(batch.size, Image.NEAREST).save(r.out, format="PNG")
        return GenResult(seconds=30.0 * len(batch.requests), vram_gb=58.0)


class TuftsBackend(FakeBackend):
    name = "tufts"
    photo = "TD_RGB_E_1.jpg"

    def __init__(self, root: Path = TUFTS):
        self.zips = {}
        for z in sorted(root.glob("*/TD_RGB_*.zip")):
            with zipfile.ZipFile(z) as zf:
                self.zips.update(dict.fromkeys(zf.namelist(), z))

    def generate(self, batch: GenBatch) -> GenResult:
        import cv2

        for r in batch.requests:
            name = f"{r.job.identity}/{self.photo}"
            with zipfile.ZipFile(self.zips[name]) as zf:
                bgr = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            cv2.imencode(".png", bgr)[1].tofile(r.out)
        return GenResult(seconds=30.0 * len(batch.requests), vram_gb=58.0)
