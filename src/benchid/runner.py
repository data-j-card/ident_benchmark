import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from benchid.arms import ARMS, arm_references, qwen_training_pairs
from benchid.backends import Backend, GenBatch, GenRequest, TrainItem
from benchid.captions import training_text
from benchid.cost import usd_from_gpu_seconds
from benchid.jobs import GenJob, TrainSpec
from benchid.plan import Phase, Pilot
from benchid.splits import Split


class BudgetExhausted(RuntimeError):
    pass


class MissingImages(RuntimeError):
    pass


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class Runner:
    def __init__(
        self,
        pilot: Pilot,
        backend: Backend,
        out: Path,
        split_for: Callable[[str], Split],
        photos: Path,
        tracker=None,
    ) -> None:
        self.pilot, self.backend, self.out, self.split_for, self.photos = pilot, backend, out, split_for, photos
        self.tracker = tracker
        self.train_dir, self.image_dir = out / "entrenamientos", out / "imagenes"
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir.mkdir(parents=True, exist_ok=True)

    def spent_usd(self) -> float:
        records = [*self.train_dir.glob("*/resultado.json"), *self.image_dir.glob("*.json")]
        seconds = sum(json.loads(p.read_text(encoding="utf-8"))["seconds"] for p in records)
        return usd_from_gpu_seconds(seconds, self.pilot.raw["usd_por_hora"])

    def _check_budget(self) -> None:
        spent, cap = self.spent_usd(), self.pilot.raw["tope_usd"]
        if spent >= cap:
            raise BudgetExhausted(f"spent USD {spent:.2f} of a USD {cap} cap")

    def run(self, phase: Phase) -> None:
        for spec in phase.trains:
            self._train(phase.name, spec)
        batches: dict[str, list[GenJob]] = {}
        for job in phase.gens:
            if not (self.image_dir / f"{job.id}.json").exists():
                batches.setdefault(job.config_key, []).append(job)
        for jobs in batches.values():
            self._generate(phase.name, jobs)

    def _train_items(self, spec: TrainSpec) -> tuple[TrainItem, ...]:
        split = self.split_for(spec.identity)
        subject = self.pilot.train_subjects[spec.model]
        if spec.model == "qwen":
            return tuple(
                TrainItem(self.photos / p.target, training_text(subject, p.target, spec.caption),
                          tuple(self.photos / c for c in p.controls))
                for p in qwen_training_pairs(split)
            )
        return tuple(TrainItem(self.photos / p, training_text(subject, p, spec.caption), ()) for p in split.inputs)

    def _train(self, phase: str, spec: TrainSpec) -> None:
        folder = self.train_dir / spec.id
        if (folder / "resultado.json").exists():
            return
        self._check_budget()
        folder.mkdir(exist_ok=True)
        result = self.backend.train(spec, self._train_items(spec), folder)
        record = {"phase": phase, "spec": asdict(spec), "backend": self.backend.name, "loss": list(result.loss),
                  "seconds": result.seconds, "vram_gb": result.vram_gb,
                  "checkpoints": {e: p.name for e, p in result.checkpoints.items()}}
        write_json(folder / "resultado.json", record)
        if self.tracker:
            self.tracker.train(spec, record)

    def _generate(self, phase: str, jobs: list[GenJob]) -> None:
        self._check_budget()
        first = jobs[0]
        lora = None
        if first.train_id:
            trained = _read(self.train_dir / first.train_id / "resultado.json")
            lora = self.train_dir / first.train_id / trained["checkpoints"][str(first.epoch)]
        requests = tuple(
            GenRequest(job, self.pilot.prompt(job),
                       tuple(self.photos / p for p in arm_references(ARMS[job.arm], self.split_for(job.identity))),
                       self.image_dir / f"{job.id}.tmp.png")
            for job in jobs
        )
        result = self.backend.generate(GenBatch(lora, self.pilot.size, requests))
        written = [r for r in requests if r.out.exists()]
        for r in written:
            image = self.image_dir / f"{r.job.id}.png"
            os.replace(r.out, image)
            record = {"phase": phase, "job": asdict(r.job), "prompt": r.prompt, "backend": self.backend.name,
                      "refs": [p.name for p in r.refs], "seconds": result.seconds / len(written),
                      "vram_gb": result.vram_gb}
            write_json(image.with_suffix(".json"), record)
            if self.tracker:
                self.tracker.image(r.job, record, image)
        if len(written) < len(requests):
            raise MissingImages(f"{first.config_key}: backend wrote {len(written)} of {len(requests)} images")
