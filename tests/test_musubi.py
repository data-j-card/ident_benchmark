import hashlib
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from benchid.hub import Pinned, snapshot_dir
from benchid.musubi import MusubiBackend, Run, Settings
from benchid.plan import Pilot
from benchid.runner import Runner
from benchid.splits import split_by_angle

MUSUBI = Path("/m")
SCRIPTS = MUSUBI / "src" / "musubi_tuner"


def names(identity):
    return [f"{identity}/TD_RGB_E_{k}.jpg" for k in range(1, 6)] + [
        f"{identity}/TD_RGB_A_{r}_{c}.jpg" for r in range(1, 5) for c in range(9)
    ]


def option(argv, flag):
    return argv[argv.index(flag) + 1]


class FakeMusubi:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, cwd, env):
        self.calls.append((argv, env))
        if argv[1] == "download":
            folder = snapshot_dir(Path(option(argv, "--cache-dir")), argv[2], option(argv, "--revision"))
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "config.json").write_bytes(b"{}")
        if "--output_name" in argv:
            out, name, epochs = Path(option(argv, "--output_dir")), option(argv, "--output_name"), int(option(argv, "--max_train_epochs"))
            for e in range(1, epochs):
                (out / f"{name}-{e:06d}.safetensors").write_bytes(b"lora")
            (out / f"{name}.safetensors").write_bytes(b"lora")
        if "--from_file" in argv:
            save = Path(option(argv, "--save_path"))
            save.mkdir(parents=True, exist_ok=True)
            for line in Path(option(argv, "--from_file")).read_text(encoding="utf-8").splitlines():
                parts = line.split(" --")
                opts = dict(p.split(" ", 1) for p in parts[1:])
                first = Path(next(p.split(" ", 1)[1] for p in parts[1:] if p.startswith("ci ")))
                (save / f"20261130-120000-000_{opts['d']}__{first.stem}_000.png").write_bytes(b"png")
        return Run(10.0, 40.0)

    def runs(self, script):
        return [a for a, _ in self.calls if any(str(SCRIPTS / script) == x for x in a)]


@pytest.fixture
def pilot():
    return Pilot.load()


@pytest.fixture
def setup(pilot, tmp_path):
    hub = tmp_path / "hub"
    settings = Settings.load(pilot, musubi=str(MUSUBI), python="py", accelerate="acc", hf="hf", hub=str(hub))
    fake_pin = {"config.json": hashlib.sha256(b"{}").hexdigest()}
    settings = replace(settings, pins={m: tuple(replace(p, sha256=fake_pin) for p in ps) for m, ps in settings.pins.items()})
    photos = tmp_path / "fotos"
    for identity in pilot.development:
        for name in names(identity):
            (photos / name).parent.mkdir(parents=True, exist_ok=True)
            (photos / name).write_bytes(name.encode())
    fake = FakeMusubi()
    runner = Runner(pilot, MusubiBackend(settings, fake), tmp_path / "salidas", lambda i: split_by_angle(i, names(i)), photos)
    return fake, runner, hub, photos, tmp_path / "salidas"


def weight(hub, repo, revision, file):
    return str(snapshot_dir(hub, repo, revision) / file)


def qwen_weights(hub):
    return (
        weight(hub, "Comfy-Org/Qwen-Image-Edit", "f68ace85e60b4a02a323e394253731947657b7d2",
               "split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors"),
        weight(hub, "Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc", "split_files/vae/qwen_image_vae.safetensors"),
        weight(hub, "Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc",
               "split_files/text_encoders/qwen_2.5_vl_7b.safetensors"),
    )


def qwen_spec(pilot):
    return next(t for t in pilot.phase("captions").trains if t.model == "qwen" and t.caption == "B")


def test_qwen_training_runs_the_three_musubi_steps_with_the_pinned_weights(pilot, setup):
    fake, runner, hub, _, out = setup
    spec = qwen_spec(pilot)
    runner._train("captions", spec)
    folder = out / "entrenamientos" / spec.id
    toml, (dit, vae, te) = str(folder / "dataset.toml"), qwen_weights(hub)
    assert fake.runs("qwen_image_cache_latents.py") == [[
        "py", str(SCRIPTS / "qwen_image_cache_latents.py"), "--dataset_config", toml, "--vae", vae,
        "--model_version", "edit-2511",
    ]]
    assert fake.runs("qwen_image_cache_text_encoder_outputs.py") == [[
        "py", str(SCRIPTS / "qwen_image_cache_text_encoder_outputs.py"), "--dataset_config", toml,
        "--text_encoder", te, "--batch_size", "1", "--model_version", "edit-2511",
    ]]
    assert fake.runs("qwen_image_train_network.py") == [[
        "acc", "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
        str(SCRIPTS / "qwen_image_train_network.py"), "--dit", dit, "--vae", vae, "--text_encoder", te,
        "--dataset_config", toml, "--model_version", "edit-2511", "--sdpa", "--mixed_precision", "bf16",
        "--timestep_sampling", "shift", "--weighting_scheme", "none", "--discrete_flow_shift", "2.2",
        "--optimizer_type", "adamw8bit", "--gradient_checkpointing", "--max_data_loader_n_workers", "2",
        "--persistent_data_loader_workers", "--network_module", "networks.lora_qwen_image",
        "--save_every_n_epochs", "1", "--learning_rate", "5e-05", "--network_dim", "16",
        "--max_train_epochs", "16", "--seed", "42", "--output_dir", str(folder), "--output_name", "lora",
    ]]


def test_qwen_dataset_pairs_each_input_with_three_controls_that_never_include_it(pilot, setup):
    _, runner, _, photos, out = setup
    spec = qwen_spec(pilot)
    runner._train("captions", spec)
    folder = out / "entrenamientos" / spec.id
    rows = [json.loads(line) for line in (folder / "datos.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5
    for row in rows:
        controls = [row[f"control_path_{k}"] for k in range(3)]
        assert "control_path_3" not in row
        assert row["image_path"] not in controls and len(set(controls)) == 3
        assert row["caption"].startswith("Create a new photograph of ohwx person")
    assert {Path(r["image_path"]).name for r in rows} == {
        "TD_RGB_E_1.jpg", "TD_RGB_E_2.jpg", "TD_RGB_E_4.jpg", "TD_RGB_A_1_2.jpg", "TD_RGB_A_1_6.jpg"}
    dataset = tomllib.loads((folder / "dataset.toml").read_text(encoding="utf-8"))
    assert dataset["general"] == {"resolution": [1024, 1024], "enable_bucket": True}
    assert dataset["datasets"] == [{"image_jsonl_file": str(folder / "datos.jsonl"),
                                    "cache_directory": str(folder / "cache"), "control_resolution": [1024, 1024]}]


def test_training_maps_every_epoch_to_musubi_s_checkpoint_name(pilot, setup):
    _, runner, _, _, out = setup
    spec = qwen_spec(pilot)
    runner._train("captions", spec)
    record = json.loads((out / "entrenamientos" / spec.id / "resultado.json").read_text())
    assert record["checkpoints"]["8"] == "lora-000008.safetensors"
    assert record["checkpoints"]["16"] == "lora.safetensors"
    assert len(record["checkpoints"]) == 16
    assert record["loss"] == []
    assert record["seconds"] == 30.0


def test_musubi_runs_offline_against_the_pinned_tokenizer_and_processor(pilot, setup):
    fake, runner, hub, _, _ = setup
    runner._train("captions", qwen_spec(pilot))
    downloads = [a for a, _ in fake.calls if a[1] == "download"]
    assert {a[2] for a in downloads} >= {"Comfy-Org/Qwen-Image-Edit", "Qwen/Qwen-Image", "Qwen/Qwen-Image-Edit"}
    for repo, revision in (("Qwen/Qwen-Image", "75e0b4be04f60ec59a75f475837eced720f823b6"),
                           ("Qwen/Qwen-Image-Edit", "ac7f9318f633fc4b5778c59367c8128225f1e3de")):
        assert (hub / f"models--{repo.replace('/', '--')}" / "refs" / "main").read_text() == revision
    musubi_envs = [env for a, env in fake.calls if a[1] != "download"]
    assert musubi_envs and all(env == {"HF_HUB_CACHE": str(hub), "HF_HUB_OFFLINE": "1"} for env in musubi_envs)


def test_qwen_reference_arm_generates_every_image_in_one_call_with_three_controls(pilot, setup):
    fake, runner, hub, photos, out = setup
    phase = pilot.phase("nativos")
    runner.run(replace(phase, gens=tuple(j for j in phase.gens if j.arm == "qwen_referencias")))
    (call,) = fake.runs("qwen_image_generate_image.py")
    dit, vae, te = qwen_weights(hub)
    work = Path(option(call, "--from_file")).parent
    assert call == [
        "py", str(SCRIPTS / "qwen_image_generate_image.py"), "--dit", dit, "--vae", vae, "--text_encoder", te,
        "--model_version", "edit-2511", "--resize_control_to_official_size", "--attn_mode", "sdpa",
        "--output_type", "images", "--append_original_name", "--image_size", "1248", "832",
        "--infer_steps", "40", "--guidance_scale", "4.0", "--negative_prompt", " ",
        "--save_path", str(work / "salida"), "--from_file", str(work / "prompts.txt"),
    ]
    images = sorted((out / "imagenes").glob("*.png"))
    assert len(images) == 60


def test_qwen_prompt_lines_carry_the_seed_and_references_of_their_own_job(pilot, setup):
    fake, runner, _, photos, out = setup
    lines = {}
    original = fake.__call__

    def capture(argv, cwd, env):
        if "--from_file" in argv:
            lines["text"] = Path(option(argv, "--from_file")).read_text(encoding="utf-8").splitlines()
            lines["work"] = Path(option(argv, "--from_file")).parent
        return original(argv, cwd, env)

    runner.backend.execute = capture
    phase = pilot.phase("nativos")
    jobs = tuple(j for j in phase.gens if j.arm == "qwen_referencias")
    runner.run(replace(phase, gens=jobs))
    assert len(lines["text"]) == len(jobs)
    for job, line in zip(jobs, lines["text"]):
        prompt, *opts = line.split(" --")
        assert prompt == pilot.prompt(job)
        controls = [o[3:] for o in opts if o.startswith("ci ")]
        assert controls == [str(lines["work"] / f"{job.id}.jpg"),
                            str(photos / job.identity / "TD_RGB_A_1_2.jpg"),
                            str(photos / job.identity / "TD_RGB_A_1_6.jpg")]
        assert f"d {42 + job.repeat}" in opts
        record = json.loads((out / "imagenes" / f"{job.id}.json").read_text())
        assert record["refs"] == ["TD_RGB_E_1.jpg", "TD_RGB_A_1_2.jpg", "TD_RGB_A_1_6.jpg"]


def test_qwen_lora_arm_loads_the_checkpoint_of_its_epoch_and_no_other_flag_changes(pilot, setup):
    fake, runner, _, _, out = setup
    phase = pilot.phase("captions")
    spec = qwen_spec(pilot)
    runner.run(replace(phase, trains=(spec,), gens=tuple(j for j in phase.gens if j.train_id == spec.id)))
    calls = fake.runs("qwen_image_generate_image.py")
    assert len(calls) == 2
    folder = out / "entrenamientos" / spec.id
    loras = sorted(option(c, "--lora_weight") for c in calls)
    assert loras == sorted([str(folder / "lora-000008.safetensors"), str(folder / "lora.safetensors")])
    assert all(option(c, "--lora_multiplier") == "1.0" for c in calls)
    assert len(list((out / "imagenes").glob("*.png"))) == 20


def test_an_image_musubi_failed_to_save_is_not_recorded_and_the_rest_are(pilot, setup):
    fake, runner, _, _, out = setup
    original = fake.__call__

    def lose_one(argv, cwd, env):
        run = original(argv, cwd, env)
        if "--from_file" in argv:
            next(Path(option(argv, "--save_path")).glob("*.png")).unlink()
        return run

    runner.backend.execute = lose_one
    phase = pilot.phase("nativos")
    with pytest.raises(RuntimeError):
        runner.run(replace(phase, gens=tuple(j for j in phase.gens if j.arm == "qwen_referencias")))
    assert len(list((out / "imagenes").glob("*.json"))) == 59
