import json
from dataclasses import asdict

import numpy as np
import pytest

from benchid.embed import Face
from benchid.jobs import GenJob
from benchid.measurement import aggregate, frozen, gallery_anchors, measure_run, read_run

TAU = 0.3


def job(arm, identity, scenario="P01"):
    return GenJob(arm, "w", identity, scenario, 42)


def face(s_id):
    return {"detected": s_id is not None, "s_id": s_id}


def unit(k):
    v = np.zeros(512, dtype=np.float32)
    v[k] = 1.0
    return v


def test_tau_is_read_from_the_frozen_calibration():
    point = frozen()
    assert point.far == 1e-3
    assert point.tau == 0.27628806742734596
    assert point.ceiling == 0.8793903056507473
    assert round(point.control, 4) == 0.5175


def test_an_image_without_a_face_counts_as_a_miss():
    records = [(asdict(job("qwen_referencias", "4", f"P0{k}")), m)
               for k, m in enumerate([face(0.9), face(0.5), face(0.1), face(None)])]
    (config,) = aggregate(records, TAU)
    assert config.n == 4
    assert config.detection_rate == 0.75
    assert config.r == 0.5


def test_aggregation_groups_by_configuration_and_keeps_each_identity():
    records = [
        (asdict(job("qwen_referencias", "4", "P01")), face(0.9)),
        (asdict(job("qwen_referencias", "4", "P02")), face(None)),
        (asdict(job("qwen_referencias", "11", "P01")), face(0.8)),
        (asdict(job("qwen_referencias", "11", "P02")), face(0.7)),
        (asdict(job("hidream_referencias", "4", "P01")), face(0.1)),
    ]
    by_config = {c.config: c for c in aggregate(records, TAU)}
    assert set(by_config) == {"qwen_referencias", "hidream_referencias"}
    assert by_config["qwen_referencias"].r == 0.75
    assert by_config["qwen_referencias"].r_by_identity == {"4": 0.5, "11": 1.0}
    assert by_config["hidream_referencias"].r_by_identity == {"4": 0.0}


def embeddings_with(input_vec, gallery_vec):
    photos = ["7/TD_RGB_E_1.jpg", "7/TD_RGB_A_1_2.jpg", "7/TD_RGB_A_1_0.jpg", "7/TD_RGB_A_1_1.jpg"]
    emb = np.stack([input_vec, input_vec, gallery_vec, gallery_vec])
    return {"photo": np.array(photos), "identity": np.full(4, 7), "embedding": emb}


def fake_run(tmp_path, jobs):
    images = tmp_path / "imagenes"
    images.mkdir()
    for j in jobs:
        (images / f"{j.id}.png").write_bytes(b"")
        (images / f"{j.id}.json").write_text(json.dumps({"job": asdict(j)}), encoding="utf-8")


class FakeEmbed:
    def __init__(self, faces):
        self.faces, self.calls = faces, []

    def __call__(self, path):
        self.calls.append(path.name)
        return self.faces.pop(0)


def test_s_id_is_taken_against_the_gallery_anchor_not_the_inputs(tmp_path):
    anchors = gallery_anchors(embeddings_with(unit(0), unit(1)))
    fake_run(tmp_path, [job("qwen_referencias", "7")])
    measure_run(tmp_path, FakeEmbed([Face(True, 0.9, 100, 120, unit(1))]), anchors, "antelopev2")
    ((_, record),) = read_run(tmp_path)
    assert record["s_id"] == pytest.approx(1.0)
    assert record["embedder"] == "antelopev2"


def test_a_second_run_skips_images_already_measured(tmp_path):
    anchors = gallery_anchors(embeddings_with(unit(0), unit(1)))
    jobs = [job("qwen_referencias", "7", s) for s in ("P01", "P02")]
    fake_run(tmp_path, jobs)
    no_face = Face(False, 0.0, 0, 0, np.full(512, np.nan, dtype=np.float32))
    assert measure_run(tmp_path, FakeEmbed([no_face, Face(True, 0.8, 90, 110, unit(0))]), anchors, "m") == 2
    assert sorted(m["s_id"] for _, m in read_run(tmp_path) if m["detected"]) == [pytest.approx(0.0)]
    assert [m["s_id"] for _, m in read_run(tmp_path) if not m["detected"]] == [None]
    embed = FakeEmbed([])
    assert measure_run(tmp_path, embed, anchors, "m") == 0
    assert embed.calls == []
