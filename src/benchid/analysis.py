import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
from scipy import stats

from benchid.arms import ARMS, Model
from benchid.jobs import GenJob
from benchid.stats import (
    Estimate,
    cluster_bootstrap_mean,
    design_effect,
    icc1,
    icc1_interval,
    mean_squares,
    t_interval_of_means,
)

REFERENCES = "referencias"
SEED = 42
K = TypeVar("K")


@dataclass(frozen=True)
class Image:
    model: Model
    variant: str
    identity: str
    scenario: str
    family: str
    repeat: int
    s_id: float | None
    vqa: float | None
    seconds: float
    backend: str


@dataclass(frozen=True)
class Training:
    model: Model
    variant: str
    identity: str
    seconds: float


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lora_variant(spec: dict, epoch: int) -> str:
    return f"caption={spec['caption']} rank={spec['rank']} lr={spec['lr']:g} epoch={epoch}"


def load_run(out: Path, families: dict[str, str]) -> tuple[list[Image], list[Training]]:
    specs = {p.parent.name: _json(p) for p in (out / "entrenamientos").glob("*/resultado.json")}
    images = []
    for meta in sorted((out / "imagenes").glob("*.json")):
        record, measured = _json(meta), _json(out / "mediciones" / meta.name)
        judged = out / "adherencia" / meta.name
        job = GenJob(**record["job"])
        variant = (lora_variant(specs[job.train_id]["spec"], job.epoch)
                   if job.train_id is not None and job.epoch is not None else REFERENCES)
        images.append(Image(
            ARMS[job.arm].model, variant, job.identity, job.scenario, families[job.scenario], job.repeat,
            measured["s_id"], _json(judged)["vqascore"] if judged.exists() else None, record["seconds"], record["backend"],
        ))
    trainings = [
        Training(r["spec"]["model"], lora_variant(r["spec"], int(epoch)), r["spec"]["identity"],
                 r["seconds"] * int(epoch) / r["spec"]["epochs"])
        for r in specs.values() for epoch in r["checkpoints"]
    ]
    return images, trainings


def _group(images: Iterable[Image], key: Callable[[Image], K]) -> dict[K, list[Image]]:
    groups: dict[K, list[Image]] = defaultdict(list)
    for im in images:
        groups[key(im)].append(im)
    return groups


@dataclass(frozen=True)
class Effect:
    t: Estimate
    bootstrap: Estimate
    by_identity: dict[str, float]
    dropped_cells: dict[str, int]


def _effect(d: dict[str, float], dropped: dict[str, int]) -> Effect:
    ids = sorted(d, key=int)
    values = np.array([d[i] for i in ids])
    boot = cluster_bootstrap_mean(values, np.array(ids), rng=np.random.default_rng(SEED))
    return Effect(t_interval_of_means(values), boot, {i: d[i] for i in ids}, dropped)


def match_rates(images: Iterable[Image], tau: float) -> dict[str, float]:
    return {i: float(np.mean([im.s_id is not None and im.s_id >= tau for im in ims]))
            for i, ims in _group(images, lambda im: im.identity).items()}


def arm_rate(images: Iterable[Image], tau: float) -> float:
    return float(np.mean(list(match_rates(images, tau).values())))


def difference_sd(effect: "Effect") -> float | None:
    values = list(effect.by_identity.values())
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def pair(images: list[Image], model: Model, variant: str) -> tuple[list[Image], list[Image]]:
    lora = [im for im in images if im.model == model and im.variant == variant]
    covered = {im.identity for im in lora}
    ref = [im for im in images if im.model == model and im.variant == REFERENCES and im.identity in covered]
    return lora, ref


def _same_identities(lora: list[Image], ref: list[Image]) -> None:
    if {im.identity for im in lora} != {im.identity for im in ref}:
        raise ValueError("both arms must cover the same identities")


def similarity_effect(lora: list[Image], ref: list[Image]) -> Effect:
    _same_identities(lora, ref)
    cells: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {"lora": [], "ref": []})
    for arm, ims in (("lora", lora), ("ref", ref)):
        for im in ims:
            cell = cells[(im.identity, im.scenario)][arm]
            if im.s_id is not None:
                cell.append(im.s_id)
    dropped = {"lora": 0, "ref": 0}
    diffs: dict[str, list[float]] = defaultdict(list)
    for (identity, _), cell in cells.items():
        empty = [arm for arm, values in cell.items() if not values]
        for arm in empty:
            dropped[arm] += 1
        if not empty:
            diffs[identity].append(float(np.mean(cell["lora"]) - np.mean(cell["ref"])))
    return _effect({i: float(np.mean(v)) for i, v in diffs.items()}, dropped)


def match_rate_effect(lora: list[Image], ref: list[Image], tau: float) -> Effect:
    _same_identities(lora, ref)
    a, b = match_rates(lora, tau), match_rates(ref, tau)
    return _effect({i: a[i] - b[i] for i in a}, {"lora": 0, "ref": 0})


@dataclass(frozen=True)
class Detection:
    images: int
    without_face: int
    identities_affected: tuple[str, ...]


def detection(images: list[Image]) -> Detection:
    missing = [im for im in images if im.s_id is None]
    return Detection(len(images), len(missing), tuple(sorted({im.identity for im in missing}, key=int)))


@dataclass(frozen=True)
class Clustering:
    icc: float
    low: float
    high: float
    design_effect: float


def clustering(images: list[Image]) -> Clustering:
    faces = [im for im in images if im.s_id is not None]
    values, identity = np.array([im.s_id for im in faces]), np.array([im.identity for im in faces])
    rho = icc1(values, identity)
    low, high = icc1_interval(values, identity)
    return Clustering(rho, low, high, design_effect(rho, mean_squares(values, identity).n0))


@dataclass(frozen=True)
class PlanePoint:
    identity: str
    gpu_seconds: float
    images: int
    accepted: int
    fidelity: float | None


@dataclass(frozen=True)
class ArmCost:
    points: tuple[PlanePoint, ...]
    seconds_per_image: float
    match_rate: float
    seconds_per_accepted: float


def _mean_of_identity_means(values: Iterable[tuple[str, float]]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for identity, v in values:
        groups[identity].append(v)
    return float(np.mean([np.mean(v) for v in groups.values()]))


def cost_plane(images: list[Image], trainings: list[Training], tau: float) -> ArmCost:
    trained: dict[str, float] = defaultdict(float)
    for t in trainings:
        trained[t.identity] += t.seconds
    points = []
    for identity, ims in sorted(_group(images, lambda im: im.identity).items(), key=lambda kv: int(kv[0])):
        faces = [im.s_id for im in ims if im.s_id is not None]
        points.append(PlanePoint(
            identity, trained[identity] + sum(im.seconds for im in ims), len(ims),
            sum(s >= tau for s in faces), float(np.mean(faces)) if faces else None,
        ))
    per_image = float(np.mean([p.gpu_seconds / p.images for p in points]))
    rate = arm_rate(images, tau)
    return ArmCost(tuple(points), per_image, rate, per_image / rate if rate else math.inf)


@dataclass(frozen=True)
class Candidate:
    model: Model
    variant: str
    r_control: float
    vqa: float | None
    vqa_reference: float | None
    s_id: float
    above_floor: bool | None


def _mean_vqa(images: list[Image]) -> float | None:
    scores = [im.vqa for im in images if im.vqa is not None]
    return float(np.mean(scores)) if scores else None


def candidates(images: list[Image], control: float, margin: float | None) -> list[Candidate]:
    result = []
    for (model, variant), ims in sorted(_group(images, lambda im: (im.model, im.variant)).items()):
        if variant == REFERENCES:
            continue
        ref = [im for im in images if im.model == model and im.variant == REFERENCES]
        vqa, vqa_ref = _mean_vqa(ims), _mean_vqa(ref)
        floor = None if margin is None or vqa is None or vqa_ref is None else vqa >= vqa_ref - margin
        faces = [(im.identity, im.s_id) for im in ims if im.s_id is not None]
        result.append(Candidate(model, variant, arm_rate(ims, control),
                                vqa, vqa_ref, _mean_of_identity_means(faces), floor))
    return sorted(result, key=lambda c: (c.model, -c.s_id))


def repeat_spread(images: list[Image]) -> dict[Model, float]:
    spread = {}
    for model, ims in _group([im for im in images if im.variant == REFERENCES], lambda im: im.model).items():
        cells = _group(ims, lambda im: (im.identity, im.scenario))
        scores = [[im.vqa for im in c if im.vqa is not None] for c in cells.values()]
        sds = [np.std(s, ddof=1) for s in scores if len(s) > 1]
        if sds:
            spread[model] = float(np.mean(sds))
    return spread


def detectable_effect(sd: float, identities: int) -> float:
    return float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * sd / np.sqrt(identities))
