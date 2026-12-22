import shutil
from dataclasses import replace

import pytest

from benchid.paths import CONFIGS
from benchid.plan import Pilot, Weight


def test_every_model_weight_is_pinned_to_a_full_commit():
    pilot = Pilot.load()
    assert set(pilot.weights) == {"qwen", "hidream"}
    assert set(pilot.weights["qwen"]) == {"dit", "text_encoder", "vae"}
    assert set(pilot.weights["hidream"]) == {"dit"}


def test_a_branch_or_short_sha_is_rejected_as_a_pin():
    for revision in ("main", "f68ace85", "sin-fijar"):
        with pytest.raises(ValueError, match="40-hex"):
            Weight("Comfy-Org/Qwen-Image", revision, "vae.safetensors")


def test_jobs_carry_the_pinned_revisions_so_a_new_pin_yields_new_ids():
    pilot = Pilot.load()
    job = pilot.phase("nativos").gens[0]
    model = "qwen" if job.arm.startswith("qwen") else "hidream"
    assert all(w.revision in job.weights for w in pilot.weights[model].values())


def test_a_misspelled_phase_key_fails_when_the_config_loads(tmp_path):
    shutil.copytree(CONFIGS, tmp_path, dirs_exist_ok=True)
    toml = tmp_path / "piloto.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace("epocas_evaluadas", "epocas_evaluada", 1),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="epocas_evaluada"):
        Pilot.load(tmp_path)


def test_each_model_trains_with_its_own_recommended_learning_rate():
    pilot = Pilot.load()
    rates = {(t.model, t.lr) for t in pilot.phase("captions").trains}
    assert rates == {("qwen", 5e-5), ("hidream", 4e-5)}
    hiper = replace(pilot, phases={**pilot.phases, "hiper": replace(pilot.phases["hiper"], caption="A")})
    grid = {(t.model, t.lr) for t in hiper.phase("hiper").trains}
    assert grid == {("qwen", 5e-5), ("qwen", 1e-4), ("hidream", 4e-5), ("hidream", 1e-4)}


def test_an_evaluated_epoch_without_a_saved_checkpoint_fails_when_the_phase_is_built():
    pilot = Pilot.load()
    unsaved = replace(pilot, phases={**pilot.phases, "captions": replace(pilot.phases["captions"], epochs=(16, 200))})
    with pytest.raises(ValueError, match=r"\[16\]"):
        unsaved.phase("captions")


def test_every_rank_in_the_grid_trains_with_the_same_alpha():
    pilot = Pilot.load()
    hiper = replace(pilot, phases={**pilot.phases, "hiper": replace(pilot.phases["hiper"], caption="A")})
    trains = hiper.phase("hiper").trains
    assert {t.rank for t in trains} == {16, 32}
    assert {t.alpha for t in trains} == {16}


def test_the_smoke_phase_trains_one_short_lora_per_model_and_exercises_every_arm():
    phase = Pilot.load().phase("humo")
    assert {(t.model, t.epochs, t.save_every) for t in phase.trains} == {("qwen", 10, 5), ("hidream", 10, 5)}
    assert {g.arm for g in phase.gens} == {"qwen_referencias", "hidream_referencias", "qwen_lora", "hidream_lora"}
    assert {g.epoch for g in phase.gens if g.train_id} == {5, 10}
    assert {g.scenario for g in phase.gens} == {"P01"}


def test_a_phase_naming_an_unknown_scenario_fails_when_built():
    pilot = Pilot.load()
    typo = replace(pilot, phases={**pilot.phases, "humo": replace(pilot.phases["humo"], scenarios=("P99",))})
    with pytest.raises(ValueError, match="P99"):
        typo.phase("humo")


def test_a_phase_knows_its_models_and_splits_into_one_phase_per_model():
    pilot = Pilot.load()
    assert pilot.phase("sonda_hidream").models == {"hidream"}
    humo = pilot.phase("humo")
    assert humo.models == {"qwen", "hidream"}
    qwen, hidream = humo.only("qwen"), humo.only("hidream")
    assert qwen.models == {"qwen"} and hidream.models == {"hidream"}
    assert set(qwen.trains) | set(hidream.trains) == set(humo.trains)
    assert set(qwen.gens) | set(hidream.gens) == set(humo.gens)
    assert pilot.phase("sonda_hidream").only("qwen").models == frozenset()
