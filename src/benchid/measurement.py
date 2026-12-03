import json
import tomllib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchid.calibration import anchor_inputs
from benchid.embed import Face
from benchid.identity import anchor, identity_similarity, match_rate
from benchid.jobs import GenJob
from benchid.paths import CALIBRACION, CONFIGS
from benchid.records import write_json


@dataclass(frozen=True)
class Frozen:
    far: float
    tau: float
    ceiling: float
    control_fraction: float

    @property
    def control(self) -> float:
        return self.tau + self.control_fraction * (self.ceiling - self.tau)


def frozen(configs: Path = CONFIGS, result: Path = CALIBRACION / "resultado.json") -> Frozen:
    cfg = tomllib.loads((configs / "medicion.toml").read_text(encoding="utf-8"))
    raw = json.loads(result.read_text(encoding="utf-8"))
    (tau,) = [p["tau"] for p in raw["puntos"] if p["alpha"] == cfg["far"]]
    return Frozen(cfg["far"], tau, raw["techo_de_sesion"]["media"], cfg["fraccion_control"])


def gallery_anchors(d: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
    return {i: anchor(g) for i, g in anchor_inputs(d)[3].items()}


def measure_run(out: Path, embed: Callable[[Path], Face], anchors: dict[int, np.ndarray], model: str) -> int:
    dest = out / "mediciones"
    dest.mkdir(parents=True, exist_ok=True)
    measured = 0
    for meta in sorted((out / "imagenes").glob("*.json")):
        target = dest / meta.name
        if target.exists():
            continue
        identity = int(json.loads(meta.read_text(encoding="utf-8"))["job"]["identity"])
        face = embed(meta.with_suffix(".png"))
        s_id = float(identity_similarity(face.embedding, anchors[identity])[0]) if face.detected else None
        write_json(target, {"detected": face.detected, "det_score": face.det_score, "box_w": face.box_w,
                            "box_h": face.box_h, "s_id": s_id, "embedder": model})
        measured += 1
    return measured


def read_run(out: Path) -> list[tuple[dict, dict]]:
    return [
        (json.loads((out / "imagenes" / m.name).read_text(encoding="utf-8"))["job"],
         json.loads(m.read_text(encoding="utf-8")))
        for m in sorted((out / "mediciones").glob("*.json"))
    ]


@dataclass(frozen=True)
class ConfigMeasure:
    config: str
    n: int
    detection_rate: float
    r: float
    r_by_identity: dict[str, float]


def _r(measures: list[dict], tau: float) -> float:
    return match_rate(np.array([-np.inf if m["s_id"] is None else m["s_id"] for m in measures]), tau)


def aggregate(records: list[tuple[dict, dict]], tau: float) -> list[ConfigMeasure]:
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for job, m in records:
        groups[GenJob(**job).config_key][job["identity"]].append(m)
    result = []
    for config, by_identity in sorted(groups.items()):
        pooled = [m for ms in by_identity.values() for m in ms]
        result.append(ConfigMeasure(
            config, len(pooled), float(np.mean([m["detected"] for m in pooled])), _r(pooled, tau),
            {i: _r(ms, tau) for i, ms in sorted(by_identity.items(), key=lambda kv: int(kv[0]))},
        ))
    return result
