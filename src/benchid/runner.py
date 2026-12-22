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
from benchid.records import write_json
from benchid.splits import Split


class BudgetExhausted(RuntimeError):
    pass


class MissingImages(RuntimeError):
    pass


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
        return usd_from_gpu_seconds(seconds, self.pilot.usd_per_hour)

    def _check_budget(self) -> None:
        spent, cap = self.spent_usd(), self.pilot.cap_usd
        if spent >= cap:
            raise BudgetExhausted(f"spent USD {spent:.2f} of a USD {cap} cap")

    def _done(self, job: GenJob) -> bool:
        return (self.image_dir / f"{job.id}.json").exists()

    def run(self, phase: Phase) -> None:
        self._generate_missing(phase.name, [j for j in phase.gens if j.train_id is None])
        for spec in phase.trains:
            jobs = [j for j in phase.gens if j.train_id == spec.id]
            self._train(phase.name, spec, needs_weights=not all(self._done(j) for j in jobs))
            self._generate_missing(phase.name, jobs)

    def _generate_missing(self, phase: str, jobs: list[GenJob]) -> None:
        batches: dict[str, list[GenJob]] = {}
        for job in jobs:
            if not self._done(job):
                batches.setdefault(job.config_key, []).append(job)
        for batch in batches.values():
            self._generate(phase, batch)

    def _has_weights(self, folder: Path) -> bool:
        trained = json.loads((folder / "resultado.json").read_text(encoding="utf-8"))
        return all((folder / name).exists() for name in trained["checkpoints"].values())

    def _discard_images(self, train_id: str) -> None:
        for meta in self.image_dir.glob("*.json"):
            if json.loads(meta.read_text(encoding="utf-8"))["job"]["train_id"] == train_id:
                meta.with_suffix(".png").unlink(missing_ok=True)
                meta.unlink()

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

    def _train(self, phase: str, spec: TrainSpec, needs_weights: bool = True) -> None:
        folder = self.train_dir / spec.id
        if (folder / "resultado.json").exists():
            if not needs_weights or self._has_weights(folder):
                return
            self._discard_images(spec.id)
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
            trained = json.loads((self.train_dir / first.train_id / "resultado.json").read_text(encoding="utf-8"))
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
