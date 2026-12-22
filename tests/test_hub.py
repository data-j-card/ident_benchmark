import hashlib

import pytest

from benchid.hub import Pinned, download_argv, pin_main, pinned_for, weight_path
from benchid.plan import Pilot, Weight

SHA = "0b0901d99f200389e138c61946af1185f5f49a13"


def test_hidream_processor_is_pinned_to_the_reviewed_commit_with_every_file_hashed():
    (hidream,) = pinned_for("hidream")
    assert (hidream.repo, hidream.revision) == ("HiDream-ai/HiDream-O1-Image", SHA)
    assert {"config.json", "tokenizer.json", "preprocessor_config.json"} <= set(hidream.sha256)


def test_qwen_tokenizer_and_processor_loaded_from_the_hub_are_pinned_too():
    assert {p.repo for p in pinned_for("qwen")} == {"Qwen/Qwen-Image", "Qwen/Qwen-Image-Edit"}


def test_a_weight_lives_in_the_hub_cache_under_its_pinned_revision(tmp_path):
    w = Weight("Comfy-Org/HiDream-O1-Image", "7b75f4cd7e757d55d9bd1d30fb40375fb446f38c",
               "checkpoints/hidream_o1_image_bf16.safetensors")
    assert weight_path(tmp_path, w) == (tmp_path / "models--Comfy-Org--HiDream-O1-Image" / "snapshots"
                                        / "7b75f4cd7e757d55d9bd1d30fb40375fb446f38c" / "checkpoints"
                                        / "hidream_o1_image_bf16.safetensors")


def test_every_pinned_weight_is_downloaded_at_its_revision(tmp_path):
    w = Pilot.load().weights["qwen"]["dit"]
    assert download_argv("hf", tmp_path, w.repo, w.revision, [w.file]) == [
        "hf", "download", "Comfy-Org/Qwen-Image-Edit",
        "split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors",
        "--revision", "f68ace85e60b4a02a323e394253731947657b7d2", "--cache-dir", str(tmp_path),
    ]


def snapshot(tmp_path, content):
    folder = tmp_path / "models--HiDream-ai--HiDream-O1-Image" / "snapshots" / SHA
    folder.mkdir(parents=True)
    (folder / "config.json").write_bytes(content)
    return Pinned("HiDream-ai/HiDream-O1-Image", SHA, {"config.json": hashlib.sha256(b"{}").hexdigest()})


def test_pinning_points_the_unversioned_main_ref_at_the_pinned_commit(tmp_path):
    pinned = snapshot(tmp_path, b"{}")
    refs = tmp_path / "models--HiDream-ai--HiDream-O1-Image" / "refs"
    refs.mkdir()
    (refs / "main").write_text("f" * 40)
    pin_main(tmp_path, pinned, remote_main=lambda repo: SHA)
    assert (refs / "main").read_text() == SHA


def test_a_snapshot_whose_files_differ_from_the_pin_is_refused(tmp_path):
    pinned = snapshot(tmp_path, b'{"changed": 1}')
    with pytest.raises(ValueError):
        pin_main(tmp_path, pinned, remote_main=lambda repo: SHA)
    assert not (tmp_path / "models--HiDream-ai--HiDream-O1-Image" / "refs" / "main").exists()


def test_a_hub_whose_main_moved_past_the_pin_is_refused_before_anything_runs(tmp_path):
    pinned = snapshot(tmp_path, b"{}")
    with pytest.raises(ValueError, match="main"):
        pin_main(tmp_path, pinned, remote_main=lambda repo: "e" * 40)
    assert not (tmp_path / "models--HiDream-ai--HiDream-O1-Image" / "refs" / "main").exists()
