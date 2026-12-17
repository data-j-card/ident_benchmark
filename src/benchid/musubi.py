import json
import os
import subprocess
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from benchid.arms import ARMS, Model
from benchid.backends import GenBatch, GenResult, TrainItem, TrainResult
from benchid.hub import Pinned, download_argv, hub_env, hub_main, pin_main, pinned_for, weight_path
from benchid.jobs import TrainSpec
from benchid.paths import CONFIGS, REPO
from benchid.plan import Pilot, Weight

OUTPUT_NAME = "lora"
HIDREAM_DRIVER = REPO / "runs" / "hidream_lotes.py"
Argv = list[str]


@dataclass(frozen=True)
class Run:
    seconds: float
    vram_gb: float


Execute = Callable[[Argv, Path, dict[str, str]], Run]


@dataclass(frozen=True)
class Pod:
    musubi: Path
    python: str
    accelerate: str
    hf: str
    hub: Path

    def script(self, name: str) -> str:
        return str(self.musubi / "src" / "musubi_tuner" / name)


@dataclass(frozen=True)
class Settings:
    pod: Pod
    launcher: dict
    recipe: dict[Model, dict]
    data: dict
    generation: dict
    seed: int
    weights: dict[Model, dict[str, Weight]]
    pins: dict[Model, tuple[Pinned, ...]]

    @classmethod
    def load(cls, pilot: Pilot, configs: Path = CONFIGS, **pod: str) -> "Settings":
        raw = tomllib.loads((configs / "musubi.toml").read_text(encoding="utf-8"))
        cfg = {**raw["pod"], **pod}
        return cls(
            pod=Pod(Path(cfg["musubi"]), cfg["python"], cfg["accelerate"], cfg["hf"], Path(cfg["hub"])),
            launcher=raw["lanzador"],
            recipe={"qwen": raw["qwen"], "hidream": raw["hidream"]},
            data=pilot.training_data,
            generation=pilot.generation,
            seed=pilot.seed,
            weights=pilot.weights,
            pins={m: pinned_for(m, configs) for m in ("qwen", "hidream")},
        )

    def weight(self, model: Model, role: str) -> str:
        return str(weight_path(self.pod.hub, self.weights[model][role]))


def flags(table: dict) -> Argv:
    argv = []
    for key, value in table.items():
        if value is True:
            argv.append(f"--{key}")
        elif isinstance(value, list):
            argv += [f"--{key}", *map(str, value)]
        else:
            argv += [f"--{key}", str(value)]
    return argv


def checkpoints(folder: Path, epochs: int, every: int) -> dict[int, Path]:
    found = {e: folder / f"{OUTPUT_NAME}-{e:06d}.safetensors" for e in range(every, epochs, every)}
    return {**found, epochs: folder / f"{OUTPUT_NAME}.safetensors"}


def dataset_toml(jsonl: Path, cache: Path, data: dict, controls: bool) -> str:
    lines = [
        "[general]",
        f"resolution = {json.dumps(data['resolucion'])}",
        f"enable_bucket = {json.dumps(data['cubetas'])}",
        "",
        "[[datasets]]",
        f"image_jsonl_file = {json.dumps(str(jsonl))}",
        f"cache_directory = {json.dumps(str(cache))}",
    ]
    if controls:
        lines.append(f"control_resolution = {json.dumps(data['resolucion_control'])}")
    return "\n".join(lines) + "\n"


def dataset_jsonl(items: tuple[TrainItem, ...]) -> str:
    rows = (
        {"image_path": str(i.target), **{f"control_path_{k}": str(c) for k, c in enumerate(i.controls)},
         "caption": i.text}
        for i in items
    )
    return "".join(json.dumps(r) + "\n" for r in rows)


@dataclass(frozen=True)
class TrainPlan:
    files: dict[Path, str]
    argvs: tuple[Argv, ...]


@dataclass(frozen=True)
class GenPlan:
    files: dict[Path, str]
    copies: dict[Path, Path]
    argv: Argv
    outputs: dict[Path, tuple[Path, str]]


class Qwen:
    def __init__(self, s: Settings) -> None:
        self.s, self.r = s, s.recipe["qwen"]

    def train(self, spec: TrainSpec, items: tuple[TrainItem, ...], folder: Path) -> TrainPlan:
        pod, jsonl, toml = self.s.pod, folder / "datos.jsonl", folder / "dataset.toml"
        dit, vae, te = (self.s.weight("qwen", role) for role in ("dit", "vae", "text_encoder"))
        return TrainPlan(
            {jsonl: dataset_jsonl(items), toml: dataset_toml(jsonl, folder / "cache", self.s.data, controls=True)},
            (
                [pod.python, pod.script("qwen_image_cache_latents.py"), "--dataset_config", str(toml),
                 "--vae", vae, *flags(self.r["cache_latentes"])],
                [pod.python, pod.script("qwen_image_cache_text_encoder_outputs.py"), "--dataset_config", str(toml),
                 "--text_encoder", te, *flags(self.r["cache_texto"])],
                [pod.accelerate, "launch", *flags(self.s.launcher), pod.script("qwen_image_train_network.py"),
                 "--dit", dit, "--vae", vae, "--text_encoder", te, "--dataset_config", str(toml),
                 *flags(self.r["entrenamiento"]), "--save_every_n_epochs", str(spec.save_every),
                 "--learning_rate", str(spec.lr), "--network_dim", str(spec.rank),
                 "--network_alpha", str(spec.alpha),
                 "--max_train_epochs", str(spec.epochs), "--seed", str(self.s.seed),
                 "--output_dir", str(folder), "--output_name", OUTPUT_NAME],
            ),
        )

    def generate(self, batch: GenBatch, work: Path) -> GenPlan:
        g, pod = self.s.generation, self.s.pod
        width, height = batch.size
        saved, prompts = work / "salida", work / "prompts.txt"
        copies, lines, outputs = {}, [], {}
        for r in batch.requests:
            first = work / f"{r.job.id}{r.refs[0].suffix}"
            copies[first] = r.refs[0]
            controls = (first, *r.refs[1:])
            parts = [r.prompt, *(f"--ci {c}" for c in controls), f"--d {r.job.image_seed}"]
            if any(" --" in str(p) or "\n" in str(p) for p in (r.prompt, *controls)):
                raise ValueError(f"{r.job.id}: prompt or path breaks musubi's --from_file line syntax")
            lines.append(" ".join(parts))
            outputs[r.out] = (saved, f"*_{r.job.image_seed}__{r.job.id}_000.png")
        lora = ["--lora_weight", str(batch.lora), "--lora_multiplier", str(g["multiplicador_lora"])] if batch.lora else []
        argv = [
            pod.python, pod.script("qwen_image_generate_image.py"),
            "--dit", self.s.weight("qwen", "dit"), "--vae", self.s.weight("qwen", "vae"),
            "--text_encoder", self.s.weight("qwen", "text_encoder"), *flags(self.r["generacion"]),
            "--image_size", str(height), str(width), "--infer_steps", str(g["qwen"]["pasos"]),
            "--guidance_scale", str(g["qwen"]["guia"]), "--negative_prompt", g["qwen"]["negativo"],
            *lora, "--save_path", str(saved), "--from_file", str(prompts),
        ]
        return GenPlan({prompts: "\n".join(lines) + "\n"}, copies, argv, outputs)


class HiDream:
    def __init__(self, s: Settings) -> None:
        self.s, self.r = s, s.recipe["hidream"]
        self.g = s.generation["hidream"]

    def train(self, spec: TrainSpec, items: tuple[TrainItem, ...], folder: Path) -> TrainPlan:
        pod, jsonl, toml = self.s.pod, folder / "datos.jsonl", folder / "dataset.toml"
        variant = ["--model_type", self.g["variante"]]
        return TrainPlan(
            {jsonl: dataset_jsonl(items), toml: dataset_toml(jsonl, folder / "cache", self.s.data, controls=False)},
            (
                [pod.python, pod.script("hidream_o1_cache_pixel.py"), "--dataset_config", str(toml),
                 *flags(self.r["cache_pixeles"])],
                [pod.python, pod.script("hidream_o1_cache_text_encoder_outputs.py"), "--dataset_config", str(toml),
                 *variant, *flags(self.r["cache_texto"])],
                [pod.accelerate, "launch", *flags(self.s.launcher), pod.script("hidream_o1_train_network.py"),
                 "--dit", self.s.weight("hidream", "dit"), "--dataset_config", str(toml), *variant,
                 *flags(self.r["entrenamiento"]), "--save_every_n_epochs", str(spec.save_every),
                 "--learning_rate", str(spec.lr), "--network_dim", str(spec.rank),
                 "--network_alpha", str(spec.alpha),
                 "--max_train_epochs", str(spec.epochs), "--seed", str(self.s.seed),
                 "--output_dir", str(folder), "--output_name", OUTPUT_NAME],
            ),
        )

    def generate(self, batch: GenBatch, work: Path) -> GenPlan:
        width, height = batch.size
        lora = (["--lora_weight", str(batch.lora), "--lora_multiplier", str(self.s.generation["multiplicador_lora"])]
                if batch.lora else [])
        requests = {
            "argv": ["--dit", self.s.weight("hidream", "dit"), "--model_type", self.g["variante"],
                     "--image_size", str(height), str(width), "--infer_steps", str(self.g["pasos"]),
                     "--guidance_scale", str(self.g["guia"]), "--flow_shift", str(self.g["desplazamiento"]), *lora],
            "requests": [{"prompt": r.prompt, "ref_images": [str(p) for p in r.refs], "seed": r.job.image_seed,
                          "save_path": str(r.out)} for r in batch.requests],
        }
        path = work / "peticiones.json"
        return GenPlan({path: json.dumps(requests, indent=2)}, {}, [self.s.pod.python, str(HIDREAM_DRIVER), str(path)], {})


def run_process(argv: Argv, cwd: Path, env: dict[str, str]) -> Run:
    peak = [0.0]
    done = threading.Event()

    def sample() -> None:
        while not done.wait(1.0):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=False)
            if out.returncode == 0:
                peak[0] = max(peak[0], sum(float(v) for v in out.stdout.split()) / 1024)

    sampler = threading.Thread(target=sample, daemon=True)
    start = time.monotonic()
    sampler.start()
    try:
        subprocess.run(argv, cwd=cwd, env={**os.environ, **env}, check=True)
    finally:
        done.set()
        sampler.join()
    return Run(time.monotonic() - start, peak[0])


class MusubiBackend:
    name = "musubi"

    def __init__(self, settings: Settings, execute: Execute = run_process,
                 remote_main: Callable[[str], str] = hub_main) -> None:
        self.s, self.execute, self.remote_main = settings, execute, remote_main
        self.recipes = {"qwen": Qwen(settings), "hidream": HiDream(settings)}
        self.ready: set[Model] = set()

    def _prepare(self, model: Model) -> None:
        if model in self.ready:
            return
        hub = self.s.pod.hub
        for w in self.s.weights[model].values():
            self.execute(download_argv(self.s.pod.hf, hub, w.repo, w.revision, [w.file]), self.s.pod.musubi, {})
        for p in self.s.pins[model]:
            self.execute(download_argv(self.s.pod.hf, hub, p.repo, p.revision, sorted(p.sha256)), self.s.pod.musubi, {})
            pin_main(hub, p, self.remote_main)
        self.ready.add(model)

    def _run(self, argvs: tuple[Argv, ...]) -> Run:
        runs = [self.execute(argv, self.s.pod.musubi, hub_env(self.s.pod.hub)) for argv in argvs]
        return Run(sum(r.seconds for r in runs), max(r.vram_gb for r in runs))

    def train(self, spec: TrainSpec, items: tuple[TrainItem, ...], out: Path) -> TrainResult:
        self._prepare(spec.model)
        plan = self.recipes[spec.model].train(spec, items, out)
        _write(plan.files)
        run = self._run(plan.argvs)
        found = checkpoints(out, spec.epochs, spec.save_every)
        missing = [p.name for p in found.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{spec.id}: musubi did not save {missing}")
        return TrainResult(found, (), run.seconds, run.vram_gb)

    def generate(self, batch: GenBatch) -> GenResult:
        model = ARMS[batch.requests[0].job.arm].model
        self._prepare(model)
        with tempfile.TemporaryDirectory(dir=batch.requests[0].out.parent) as tmp:
            plan = self.recipes[model].generate(batch, Path(tmp))
            _write(plan.files)
            for dst, src in plan.copies.items():
                dst.write_bytes(src.read_bytes())
            run = self._run((plan.argv,))
            for out, (folder, pattern) in plan.outputs.items():
                found = sorted(folder.glob(pattern))
                if len(found) == 1:
                    os.replace(found[0], out)
        return GenResult(run.seconds, run.vram_gb)


def _write(files: dict[Path, str]) -> None:
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
