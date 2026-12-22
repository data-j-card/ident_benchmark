import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchid.arms import ARMS, Model
from benchid.captions import Variant
from benchid.jobs import GenJob, TrainSpec
from benchid.paths import CONFIGS

MODELS: tuple[Model, ...] = ("qwen", "hidream")
COMMIT = re.compile(r"[0-9a-f]{40}")


def require_commit(repo: str, revision: str) -> None:
    if not COMMIT.fullmatch(revision):
        raise ValueError(f"{repo}: revision must be a full 40-hex commit, got {revision!r}")


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    file: str

    def __post_init__(self) -> None:
        require_commit(self.repo, self.revision)

    @property
    def ref(self) -> str:
        return f"{self.repo}@{self.revision}/{self.file}"


@dataclass(frozen=True)
class Phase:
    name: str
    trains: tuple[TrainSpec, ...]
    gens: tuple[GenJob, ...]

    @property
    def models(self) -> frozenset[Model]:
        used: set[Model] = {t.model for t in self.trains}
        used.update(ARMS[g.arm].model for g in self.gens)
        return frozenset(used)

    def only(self, model: Model) -> "Phase":
        return Phase(self.name, tuple(t for t in self.trains if t.model == model),
                     tuple(g for g in self.gens if ARMS[g.arm].model == model))


@dataclass(frozen=True)
class TrainBase:
    rank: int
    alpha: int
    lr: dict[Model, float]
    epochs: int
    save_every: int


def _freeze(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict):
        return {k: _freeze(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class PhaseConfig:
    arms: tuple[str, ...] = ()
    identities: int = 0
    scenarios: tuple[str, ...] = ()
    train_epochs: int | None = None
    save_every: int | None = None
    epochs: tuple[int, ...] | None = None
    caption: Variant | None = None
    ranks: tuple[int, ...] = ()
    rates: dict[Model, tuple[float, ...]] = field(default_factory=dict)

    @classmethod
    def parse(cls, name: str, cfg: dict) -> "PhaseConfig":
        keys = {"brazos": "arms", "identidades": "identities", "escenarios": "scenarios",
                "epocas_entrenamiento": "train_epochs", "guardar_cada": "save_every", "epocas_evaluadas": "epochs",
                "caption": "caption", "rangos": "ranks", "tasas": "rates"}
        unknown = set(cfg) - set(keys)
        if unknown:
            raise ValueError(f"fases.{name}: unknown keys {sorted(unknown)}")
        values: dict[str, Any] = {keys[k]: _freeze(v) for k, v in cfg.items()}
        bad_arms = [a for a in values.get("arms", ()) if a not in ARMS]
        if bad_arms:
            raise ValueError(f"fases.{name}: unknown arms {bad_arms}")
        return cls(**values)


@dataclass(frozen=True)
class Pilot:
    seed: int
    repeats: int
    token: str
    size: tuple[int, int]
    usd_per_hour: float
    cap_usd: float
    train_base: TrainBase
    phases: dict[str, PhaseConfig]
    training_data: dict
    generation: dict
    scenarios: dict[str, str]
    families: dict[str, str]
    subjects: dict[str, str]
    train_subjects: dict[str, str]
    development: tuple[str, ...]
    weights: dict[Model, dict[str, Weight]]

    @classmethod
    def load(cls, configs: Path = CONFIGS) -> "Pilot":
        raw = tomllib.loads((configs / "piloto.toml").read_text(encoding="utf-8"))
        prompts = tomllib.loads((configs / "escenarios.toml").read_text(encoding="utf-8"))
        ids = json.loads((configs / "identidades.json").read_text(encoding="utf-8"))
        token = raw["token"]
        fill = lambda d: {k: v.format(token=token) for k, v in d.items()}
        width, height = raw["lado"]
        return cls(
            seed=raw["semilla"],
            repeats=raw["repeticiones"],
            token=token,
            size=(width, height),
            usd_per_hour=raw["usd_por_hora"],
            cap_usd=raw["tope_usd"],
            train_base=TrainBase(**raw["entrenamiento_base"]),
            phases={name: PhaseConfig.parse(name, cfg) for name, cfg in raw["fases"].items()},
            training_data=raw["datos_entrenamiento"],
            generation=raw["generacion"],
            scenarios={s["id"]: s["texto"] for s in prompts["escenario"]},
            families={s["id"]: s["encuadre"] for s in prompts["escenario"]},
            subjects=fill(prompts["sujeto"]),
            train_subjects=fill(prompts["entrenamiento"]),
            development=tuple(str(i) for i in ids["desarrollo"]),
            weights={m: {role: Weight(**w) for role, w in raw["pesos"][m].items()} for m in MODELS},
        )

    def prompt(self, job: GenJob) -> str:
        return self.subjects[job.arm] + self.scenarios[job.scenario]

    def phase(self, name: str) -> Phase:
        if name not in self.phases:
            raise ValueError(f"unknown phase {name!r}")
        cfg = self.phases[name]
        unknown = [s for s in cfg.scenarios if s not in self.scenarios]
        if unknown:
            raise ValueError(f"fases.{name}: unknown scenarios {unknown}")
        scenarios = cfg.scenarios or tuple(self.scenarios)
        identities = self.development[: cfg.identities] if cfg.identities else self.development
        trains = self._trains(name, cfg)
        native = tuple(
            GenJob(arm, self._weights(ARMS[arm].model), identity, scenario, self.seed, repeat)
            for arm in cfg.arms
            for identity in identities
            for scenario in scenarios
            for repeat in range(self.repeats + 1)
        )
        last, every = self._schedule(cfg)
        epochs = cfg.epochs or (last,)
        unsaved = [e for e in epochs if e > last or (e % every and e != last)]
        if trains and unsaved:
            raise ValueError(f"fases.{name}: epochs {unsaved} are not saved checkpoints")
        lora = tuple(
            GenJob(f"{spec.model}_lora", spec.weights, spec.identity, scenario, self.seed,
                   train_id=spec.id, epoch=epoch)
            for spec in trains
            for epoch in epochs
            for scenario in scenarios
        )
        return Phase(name, trains, native + lora)

    def _schedule(self, cfg: PhaseConfig) -> tuple[int, int]:
        return cfg.train_epochs or self.train_base.epochs, cfg.save_every or self.train_base.save_every

    def _weights(self, model: Model) -> str:
        return ";".join(f"{role}={w.ref}" for role, w in sorted(self.weights[model].items()))

    def _trains(self, name: str, cfg: PhaseConfig) -> tuple[TrainSpec, ...]:
        base = self.train_base
        ids = self.development[: cfg.identities]
        epochs, every = self._schedule(cfg)
        spec = lambda model, identity, caption, rank, lr: TrainSpec(
            model, self._weights(model), identity, caption, rank, base.alpha, lr, epochs, every
        )
        if name == "nativos":
            return ()
        if name == "humo":
            return tuple(spec(m, i, "A", base.rank, base.lr[m]) for m in MODELS for i in ids)
        if name == "sonda_hidream":
            return tuple(spec("hidream", i, "A", base.rank, base.lr["hidream"]) for i in ids)
        if name == "captions":
            return tuple(
                spec(m, i, c, base.rank, base.lr[m]) for m in MODELS for i in ids for c in ("A", "B")
            )
        if name == "hiper":
            if cfg.caption is None:
                raise ValueError("fases.hiper.caption is unset: choose it from the captions phase first")
            return tuple(
                spec(m, i, cfg.caption, r, lr)
                for m in MODELS for i in ids for r in cfg.ranks for lr in cfg.rates[m]
            )
        raise ValueError(f"unknown phase {name!r}")
