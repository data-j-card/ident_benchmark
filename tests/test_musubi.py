import hashlib
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from benchid.hub import snapshot_dir
from benchid.musubi import HIDREAM_DRIVER, MusubiBackend, Run, Settings
from benchid.plan import Pilot
from benchid.runner import Runner
from benchid.splits import tufts_photos, tufts_split

MUSUBI = Path("/m")
SCRIPTS = MUSUBI / "src" / "musubi_tuner"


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
        if argv[1] == str(HIDREAM_DRIVER):
            for request in json.loads(Path(argv[2]).read_text(encoding="utf-8"))["requests"]:
                Path(request["save_path"]).write_bytes(b"png")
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
        for name in tufts_photos(identity):
            (photos / name).parent.mkdir(parents=True, exist_ok=True)
            (photos / name).write_bytes(name.encode())
    fake = FakeMusubi()
    runner = Runner(pilot, MusubiBackend(settings, fake, lambda repo: next(p.revision for ps in settings.pins.values() for p in ps if p.repo == repo)), tmp_path / "salidas", tufts_split, photos)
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
        "--save_every_n_epochs", "50", "--learning_rate", "5e-05", "--network_dim", "16",
        "--network_alpha", "16", "--max_train_epochs", "200", "--seed", "42", "--output_dir", str(folder), "--output_name", "lora",
    ]]


def test_qwen_dataset_pairs_each_input_with_three_controls_that_never_include_it(pilot, setup):
    _, runner, _, _, out = setup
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


def test_training_maps_every_saved_epoch_to_musubi_s_checkpoint_name(pilot, setup):
    _, runner, _, _, out = setup
    spec = qwen_spec(pilot)
    runner._train("captions", spec)
    record = json.loads((out / "entrenamientos" / spec.id / "resultado.json").read_text())
    assert record["checkpoints"] == {"50": "lora-000050.safetensors", "100": "lora-000100.safetensors",
                                     "150": "lora-000150.safetensors", "200": "lora.safetensors"}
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
    assert musubi_envs and all(env == {"HF_HUB_CACHE": str(hub)} for env in musubi_envs)


def test_qwen_reference_arm_generates_every_image_in_one_call_with_three_controls(pilot, setup):
    fake, runner, hub, _, out = setup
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
    for job, line in zip(jobs, lines["text"], strict=True):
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
    folder = out / "entrenamientos" / spec.id
    loras = sorted(option(c, "--lora_weight") for c in calls)
    assert loras == sorted([str(folder / f"lora-{e:06d}.safetensors") for e in (50, 100, 150)]
                           + [str(folder / "lora.safetensors")])
    assert all(option(c, "--lora_multiplier") == "1.0" for c in calls)
    assert len(list((out / "imagenes").glob("*.png"))) == 40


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


HIDREAM_DIT = ("Comfy-Org/HiDream-O1-Image", "7b75f4cd7e757d55d9bd1d30fb40375fb446f38c",
               "checkpoints/hidream_o1_image_bf16.safetensors")


def test_hidream_training_runs_pixel_cache_text_cache_and_full_t2i_lora(pilot, setup):
    fake, runner, hub, _, out = setup
    spec = pilot.phase("sonda_hidream").trains[0]
    runner._train("sonda_hidream", spec)
    folder = out / "entrenamientos" / spec.id
    toml = str(folder / "dataset.toml")
    assert fake.runs("hidream_o1_cache_pixel.py") == [[
        "py", str(SCRIPTS / "hidream_o1_cache_pixel.py"), "--dataset_config", toml, "--batch_size", "1",
    ]]
    assert fake.runs("hidream_o1_cache_text_encoder_outputs.py") == [[
        "py", str(SCRIPTS / "hidream_o1_cache_text_encoder_outputs.py"), "--dataset_config", toml,
        "--model_type", "full", "--batch_size", "16",
    ]]
    assert fake.runs("hidream_o1_train_network.py") == [[
        "acc", "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
        str(SCRIPTS / "hidream_o1_train_network.py"), "--dit", weight(hub, *HIDREAM_DIT), "--dataset_config", toml,
        "--model_type", "full", "--task", "t2i", "--mixed_precision", "bf16", "--timestep_sampling", "uniform",
        "--weighting_scheme", "none", "--noise_scale_start", "8.0", "--noise_scale_end", "8.0",
        "--noise_clip_std", "0.0", "--optimizer_type", "adamw8bit", "--gradient_checkpointing",
        "--skip_t2i_visual_dummy", "--network_module", "networks.lora_hidream_o1", "--save_every_n_epochs", "50",
        "--learning_rate", "4e-05", "--network_dim", "16", "--network_alpha", "16",
        "--max_train_epochs", "200", "--seed", "42",
        "--output_dir", str(folder), "--output_name", "lora",
    ]]
    rows = [json.loads(line) for line in (folder / "datos.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5 and all(set(r) == {"image_path", "caption"} for r in rows)
    assert {r["caption"] for r in rows} == {"a photo of ohwx person"}
    dataset = tomllib.loads((folder / "dataset.toml").read_text(encoding="utf-8"))
    assert dataset["general"] == {"resolution": [1024, 1024], "enable_bucket": True}
    assert "control_resolution" not in dataset["datasets"][0]
    hub_ref = hub / "models--HiDream-ai--HiDream-O1-Image" / "refs" / "main"
    assert hub_ref.read_text() == "0b0901d99f200389e138c61946af1185f5f49a13"


def capture_driver(runner, fake):
    batches = []

    def run(argv, cwd, env):
        if argv[1] == str(HIDREAM_DRIVER):
            assert argv[0] == "py" and len(argv) == 3
            batches.append(json.loads(Path(argv[2]).read_text(encoding="utf-8")))
        return fake(argv, cwd, env)

    runner.backend.execute = run
    return batches


def test_hidream_reference_arm_sends_every_image_to_one_driver_call_with_e1_only(pilot, setup):
    fake, runner, hub, photos, out = setup
    batches = capture_driver(runner, fake)
    phase = pilot.phase("nativos")
    jobs = tuple(j for j in phase.gens if j.arm == "hidream_referencias")
    runner.run(replace(phase, gens=jobs))
    (batch,) = batches
    assert batch["argv"] == ["--dit", weight(hub, *HIDREAM_DIT), "--model_type", "full", "--image_size", "1248", "832",
                             "--infer_steps", "50", "--guidance_scale", "5.0", "--flow_shift", "3.0"]
    assert [r["seed"] for r in batch["requests"]] == [42 + j.repeat for j in jobs]
    assert [r["ref_images"] for r in batch["requests"]] == [[str(photos / j.identity / "TD_RGB_E_1.jpg")] for j in jobs]
    assert [r["prompt"] for r in batch["requests"]] == [pilot.prompt(j) for j in jobs]
    assert len(list((out / "imagenes").glob("*.png"))) == len(jobs) == 60


def test_hidream_lora_arm_is_text_only_and_loads_its_epoch_checkpoint(pilot, setup):
    fake, runner, hub, _, out = setup
    batches = capture_driver(runner, fake)
    phase = pilot.phase("sonda_hidream")
    runner.run(phase)
    (batch,) = batches
    folder = out / "entrenamientos" / phase.trains[0].id
    assert batch["argv"][-4:] == ["--lora_weight", str(folder / "lora.safetensors"), "--lora_multiplier", "1.0"]
    assert batch["argv"][:-4] == ["--dit", weight(hub, *HIDREAM_DIT), "--model_type", "full", "--image_size", "1248",
                                  "832", "--infer_steps", "50", "--guidance_scale", "5.0", "--flow_shift", "3.0"]
    assert all(r["ref_images"] == [] for r in batch["requests"])
    assert {Path(r["save_path"]).name for r in batch["requests"]} == {f"{j.id}.tmp.png" for j in phase.gens}
    assert len(list((out / "imagenes").glob("*.png"))) == 10
