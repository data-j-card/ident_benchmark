import json
from dataclasses import replace

import pytest

from benchid.backends import FakeBackend
from benchid.plan import Pilot
from benchid.runner import BudgetExhausted, MissingImages, Runner
from benchid.splits import split_by_angle


def names(identity):
    return [f"{identity}/TD_RGB_E_{k}.jpg" for k in range(1, 6)] + [
        f"{identity}/TD_RGB_A_{r}_{c}.jpg" for r in range(1, 5) for c in range(9)
    ]


@pytest.fixture
def pilot():
    return Pilot.load()


class RecordingBackend(FakeBackend):
    def __init__(self):
        self.batches = []

    def generate(self, batch):
        self.batches.append(batch)
        return super().generate(batch)


def runner(pilot, tmp_path, backend=None):
    return Runner(pilot, backend or FakeBackend(), tmp_path, lambda i: split_by_angle(i, names(i)), tmp_path / "fotos")


def test_native_phase_covers_both_reference_arms_for_every_development_identity_and_scenario(pilot):
    phase = pilot.phase("nativos")
    cells = {(j.arm, j.identity, j.scenario) for j in phase.gens}
    assert len(cells) == 2 * 3 * 10
    assert not phase.trains


def test_captions_phase_trains_both_variants_on_both_models(pilot):
    trains = pilot.phase("captions").trains
    assert {(t.model, t.caption) for t in trains} == {("qwen", "A"), ("qwen", "B"), ("hidream", "A"), ("hidream", "B")}
    assert len(trains) == 8


def test_hyperparameter_phase_refuses_to_run_before_a_caption_is_chosen(pilot):
    with pytest.raises(ValueError, match="caption"):
        pilot.phase("hiper")


def test_a_second_run_resumes_without_redoing_or_paying_again(pilot, tmp_path):
    r = runner(pilot, tmp_path)
    r.run(pilot.phase("sonda_hidream"))
    images = sorted((tmp_path / "imagenes").glob("*.png"))
    spent = r.spent_usd()
    stamps = [p.stat().st_mtime_ns for p in images]
    r.run(pilot.phase("sonda_hidream"))
    assert sorted((tmp_path / "imagenes").glob("*.png")) == images
    assert [p.stat().st_mtime_ns for p in images] == stamps
    assert r.spent_usd() == spent
    assert len(images) == 10


def test_a_lora_image_records_the_checkpoint_it_was_generated_from(pilot, tmp_path):
    runner(pilot, tmp_path).run(pilot.phase("sonda_hidream"))
    record = json.loads(next((tmp_path / "imagenes").glob("*.json")).read_text())
    assert record["job"]["arm"] == "hidream_lora"
    assert record["job"]["epoch"] == 16
    assert record["refs"] == []


def test_runs_stop_once_the_spend_reaches_the_cap(pilot, tmp_path):
    capped = replace(pilot, cap_usd=0.05)
    r = runner(capped, tmp_path)
    with pytest.raises(BudgetExhausted):
        r.run(capped.phase("nativos"))
    assert 0 < len(list((tmp_path / "imagenes").glob("*.png"))) < len(capped.phase("nativos").gens)


def test_each_configuration_is_generated_in_one_batch_with_its_own_checkpoint(pilot, tmp_path):
    backend = RecordingBackend()
    phase = pilot.phase("captions")
    runner(pilot, tmp_path, backend).run(phase)
    keys = [{r.job.config_key for r in b.requests} for b in backend.batches]
    assert all(len(k) == 1 for k in keys)
    assert len(backend.batches) == len({j.config_key for j in phase.gens}) == 16
    assert sum(len(b.requests) for b in backend.batches) == len(phase.gens)
    for b in backend.batches:
        job = b.requests[0].job
        assert b.lora.parent.name == job.train_id
        assert b.lora.name == f"epoch-{job.epoch:03d}.safetensors"


def test_a_resumed_run_batches_only_the_images_still_missing(pilot, tmp_path):
    phase = pilot.phase("nativos")
    runner(pilot, tmp_path).run(phase)
    lost = [phase.gens[0], phase.gens[1], phase.gens[-1]]
    for job in lost:
        (tmp_path / "imagenes" / f"{job.id}.json").unlink()
    backend = RecordingBackend()
    runner(pilot, tmp_path, backend).run(phase)
    assert [{r.job for r in b.requests} for b in backend.batches] == [{lost[0], lost[1]}, {lost[2]}]
    assert len(list((tmp_path / "imagenes").glob("*.json"))) == len(phase.gens)


def test_a_batch_records_the_seconds_of_each_image_so_spend_adds_up(pilot, tmp_path):
    r = runner(pilot, tmp_path)
    r.run(pilot.phase("nativos"))
    seconds = [json.loads(p.read_text())["seconds"] for p in (tmp_path / "imagenes").glob("*.json")]
    assert sum(seconds) == 30.0 * len(pilot.phase("nativos").gens)


class FlakyBackend(FakeBackend):
    def generate(self, batch):
        result = super().generate(batch)
        batch.requests[0].out.unlink()
        return result


def test_images_a_batch_did_write_are_kept_and_the_missing_one_is_reported(pilot, tmp_path):
    phase = pilot.phase("sonda_hidream")
    with pytest.raises(MissingImages):
        runner(pilot, tmp_path, FlakyBackend()).run(phase)
    assert len(list((tmp_path / "imagenes").glob("*.json"))) == len(phase.gens) - 1
    backend = RecordingBackend()
    runner(pilot, tmp_path, backend).run(phase)
    assert [len(b.requests) for b in backend.batches] == [1]


def test_repeats_of_a_native_job_are_different_images(pilot, tmp_path):
    r = runner(pilot, tmp_path)
    r.run(pilot.phase("nativos"))
    gens = pilot.phase("nativos").gens
    first, second = (next(j for j in gens if j.repeat == k) for k in (0, 1))
    assert replace(first, repeat=1) == second
    pixels = [(tmp_path / "imagenes" / f"{j.id}.png").read_bytes() for j in (first, second)]
    assert pixels[0] != pixels[1]
