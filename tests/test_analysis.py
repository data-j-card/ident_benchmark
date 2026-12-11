import json

import numpy as np
import pytest

from benchid.analysis import (
    REFERENCES,
    Image,
    Training,
    candidates,
    cost_plane,
    load_run,
    match_rate_effect,
    pair,
    similarity_effect,
)
from benchid.arms import Model
from benchid.backends import FakeBackend
from benchid.plan import Pilot
from benchid.runner import Runner
from benchid.splits import tufts_split
from benchid.stats import icc1, icc1_interval

TAU = 0.3


def im(variant, identity, scenario, s_id, repeat=0, model: Model = "qwen", vqa=None, seconds=10.0, family="f"):
    return Image(model, variant, identity, scenario, family, repeat, s_id, vqa, seconds, "falso")


def test_identity_difference_averages_cells_and_drops_a_cell_without_any_face():
    lora = [im("v", "4", "P01", 0.8), im("v", "4", "P02", None), im("v", "11", "P01", 0.6), im("v", "11", "P02", 0.7)]
    ref = [im(REFERENCES, "4", "P01", 0.5, 0), im(REFERENCES, "4", "P01", 0.7, 1), im(REFERENCES, "4", "P02", 0.9),
           im(REFERENCES, "11", "P01", 0.6), im(REFERENCES, "11", "P02", 0.5)]
    effect = similarity_effect(lora, ref)
    assert effect.by_identity == pytest.approx({"4": 0.2, "11": 0.1})
    assert effect.dropped_cells == {"lora": 1, "ref": 0}
    assert effect.t.point == pytest.approx(0.15)
    assert effect.t.n_identities == 2


def test_an_image_without_a_face_is_a_miss_in_the_match_rate():
    lora = [im("v", "4", "P01", None), im("v", "4", "P02", 0.9), im("v", "11", "P01", 0.9), im("v", "11", "P02", 0.9)]
    ref = [im(REFERENCES, "4", "P01", 0.9), im(REFERENCES, "4", "P02", 0.9),
           im(REFERENCES, "11", "P01", 0.1), im(REFERENCES, "11", "P02", 0.9)]
    effect = match_rate_effect(lora, ref, TAU)
    assert effect.by_identity == {"4": -0.5, "11": 0.5}


def test_arms_covering_different_identities_are_refused():
    with pytest.raises(ValueError, match="same identities"):
        similarity_effect([im("v", "4", "P01", 0.5)], [im(REFERENCES, "11", "P01", 0.5)])


def test_the_reference_arm_is_paired_only_on_the_identities_the_lora_covers():
    images = [im("v", "4", "P01", 0.5), im(REFERENCES, "4", "P01", 0.5), im(REFERENCES, "11", "P01", 0.5),
              im(REFERENCES, "4", "P01", 0.5, model="hidream")]
    lora, ref = pair(images, "qwen", "v")
    assert {r.identity for r in ref} == {"4"} and all(r.model == "qwen" for r in ref)
    assert len(lora) == 1


def test_gpu_time_per_image_over_tau_charges_the_training_to_its_identity():
    lora = [im("v", "4", "P01", 0.9, seconds=20.0), im("v", "4", "P02", 0.1, seconds=20.0)]
    ref = [im(REFERENCES, "4", "P01", 0.9, seconds=30.0), im(REFERENCES, "4", "P02", 0.9, seconds=30.0)]
    a = cost_plane(lora, [Training("qwen", "v", "4", 600.0)], TAU)
    (point,) = a.points
    assert (point.gpu_seconds, point.images, point.accepted, point.fidelity) == (640.0, 2, 1, pytest.approx(0.5))
    assert a.seconds_per_image == 320.0
    assert a.seconds_per_accepted == 640.0
    assert cost_plane(ref, [], TAU).seconds_per_accepted == 30.0


def test_the_adherence_floor_is_only_judged_once_a_margin_is_given():
    images = [im("a", "4", "P01", 0.8, vqa=0.70), im("b", "4", "P01", 0.6, vqa=0.50),
              im(REFERENCES, "4", "P01", 0.5, vqa=0.60)]
    assert {c.above_floor for c in candidates(images, 0.5, None)} == {None}
    judged = candidates(images, 0.5, margin=0.05)
    assert [(c.variant, c.above_floor) for c in judged] == [("a", True), ("b", False)]
    assert [c.r_control for c in judged] == [1.0, 1.0]


def test_the_icc_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(42)
    identity = np.repeat(np.arange(30), 6)
    values = rng.normal(size=30)[identity] + rng.normal(size=identity.size)
    low, high = icc1_interval(values, identity)
    assert low < icc1(values, identity) < high


def test_a_fake_run_loads_into_paired_arms(tmp_path):
    pilot = Pilot.load()
    runner = Runner(pilot, FakeBackend(), tmp_path, tufts_split, tmp_path / "fotos")
    runner.run(pilot.phase("nativos"))
    runner.run(pilot.phase("sonda_hidream"))
    (tmp_path / "mediciones").mkdir()
    for meta in (tmp_path / "imagenes").glob("*.json"):
        s_id = (int(meta.stem[:4], 16) % 100) / 100
        (tmp_path / "mediciones" / meta.name).write_text(json.dumps({"s_id": s_id}), encoding="utf-8")
    images, trainings = load_run(tmp_path, pilot.families)
    variants = {i.variant for i in images if i.model == "hidream"} - {REFERENCES}
    assert variants == {"caption=A rank=16 lr=4e-05 epoch=200"}
    lora, ref = pair(images, "hidream", variants.pop())
    assert len(lora) == len(pilot.scenarios)
    assert len(ref) == len(pilot.scenarios) * (pilot.repeats + 1)
    assert {t.identity for t in trainings} == {pilot.development[0]}
    assert {i.backend for i in images} == {"falso"}


def test_each_checkpoint_is_charged_the_training_time_up_to_its_epoch(tmp_path):
    spec = {"model": "qwen", "identity": "4", "caption": "A", "rank": 16, "lr": 5e-05, "epochs": 16}
    folder = tmp_path / "entrenamientos" / "t1"
    folder.mkdir(parents=True)
    (folder / "resultado.json").write_text(json.dumps(
        {"spec": spec, "seconds": 1600.0, "checkpoints": {"4": "a", "8": "b", "16": "c"}}), encoding="utf-8")
    _, trainings = load_run(tmp_path, {})
    assert {t.variant.rsplit("=", 1)[1]: t.seconds for t in trainings} == {"4": 400.0, "8": 800.0, "16": 1600.0}


def test_identical_images_within_each_identity_give_an_icc_of_one():
    identity = np.repeat(np.arange(3), 4)
    values = np.array([0.9, 0.5, 0.7])[identity]
    assert icc1(values, identity) == 1.0
    assert icc1_interval(values, identity) == (1.0, 1.0)
