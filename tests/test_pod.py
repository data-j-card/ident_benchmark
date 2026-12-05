import io
import json
import sys
import threading
import urllib.error
from dataclasses import replace
from email.message import Message
from pathlib import Path

import pytest

from benchid.plan import Pilot
from benchid.pod import (
    Commands,
    Endpoint,
    LocalRemote,
    PodConfig,
    Runpod,
    bootstrap,
    pod_commands,
    run_session,
)


@pytest.fixture
def cfg():
    return PodConfig.load()


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeApi:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request):
        self.requests.append((request.method, request.full_url, json.loads(request.data) if request.data else None))
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            raise urllib.error.HTTPError(request.full_url, reply, "refused", Message(), io.BytesIO(b"no capacity"))
        return Response(json.dumps(reply).encode() if reply is not None else b"")


def test_creation_falls_back_to_the_next_80gb_gpu_and_opens_ssh(cfg):
    api = FakeApi([500, {"id": "abc", "cost": 1.79}])
    created = Runpod("key", api).create(cfg, "piloto")
    assert (created.pod_id, created.gpu, created.usd_per_hour) == ("abc", cfg.gpus[1], 1.79)
    (_, _, first), (method, url, body) = api.requests
    assert first["gpu"]["id"] == cfg.gpus[0]
    assert method == "POST" and url == "https://api.runpod.io/v2/pods"
    assert body["ports"] == ["22/tcp"] and body["disk"] == cfg.disk_gb and body["image"] == cfg.image


def test_the_ssh_endpoint_only_counts_once_the_pod_is_running():
    api = FakeApi([
        {"status": "STARTING", "ssh": {"direct": {"host": "1.2.3.4", "port": 4000, "username": "root"}}},
        {"status": "RUNNING", "ssh": {"direct": {"host": "1.2.3.4", "port": 4000, "username": "root"}}},
        None,
    ])
    cloud = Runpod("key", api)
    assert cloud.endpoint("abc") is None
    assert cloud.endpoint("abc") == Endpoint("1.2.3.4", 4000, "root")
    cloud.delete("abc")
    assert api.requests[-1][:2] == ("DELETE", "https://api.runpod.io/v2/pods/abc")


class FakeCloud:
    def __init__(self, polls_before_ready=2):
        self.polls, self.deleted = polls_before_ready, []

    def create(self, cfg, name):
        from benchid.pod import Created

        return Created("pod1", cfg.gpus[0], 2.0)

    def endpoint(self, pod_id):
        self.polls -= 1
        return Endpoint("h", 1, "root") if self.polls < 0 else None

    def delete(self, pod_id):
        self.deleted.append(pod_id)


class RecordingRemote:
    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def run(self, command):
        self.calls.append(("run", command))
        if self.fail_on and self.fail_on in command:
            raise RuntimeError("boom")

    def push(self, local, remote):
        self.calls.append(("push", remote))

    def pull(self, remote, local):
        self.calls.append(("pull", remote))


def test_a_session_records_every_stage_and_deletes_the_pod(cfg, tmp_path):
    remote = RecordingRemote()
    cloud = FakeCloud()
    commands = pod_commands(cfg, ["nativos"], "musubi")
    record = run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, commands, "t", sleep=lambda s: None)
    assert [s["etapa"] for s in record["etapas"]] == [
        "crear", "arranque", "subida", "preparacion", "corrida", "descarga", "eliminacion"]
    assert cloud.deleted == ["pod1"]
    assert [c[0] for c in remote.calls] == ["push", "run", "run", "run", "pull"]
    assert "sleep 21600" in remote.calls[1][1] and "DELETE" in remote.calls[1][1]
    assert json.loads((tmp_path / "sesiones" / "pod1.json").read_text())["gpu"] == cfg.gpus[0]


def test_a_failed_run_still_pulls_the_results_and_deletes_the_pod(cfg, tmp_path):
    remote, cloud = RecordingRemote(fail_on="piloto.py"), FakeCloud(0)
    with pytest.raises(RuntimeError, match="boom"):
        run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, pod_commands(cfg, ["nativos"], "musubi"),
                    "t", sleep=lambda s: None)
    assert remote.calls[-1][0] == "pull"
    assert cloud.deleted == ["pod1"]


def test_a_pod_that_never_boots_is_deleted(cfg, tmp_path):
    cloud, ticks = FakeCloud(10**9), iter(range(0, 10**6, 60))
    with pytest.raises(TimeoutError):
        run_session(cfg, cloud, lambda ep: RecordingRemote(), tmp_path, tmp_path, Commands(None, "x"), "t",
                    clock=lambda: float(next(ticks)), sleep=lambda s: None)
    assert cloud.deleted == ["pod1"]


def test_local_remote_round_trip_brings_back_what_the_pod_wrote(cfg, tmp_path):
    bundle, pod, out = tmp_path / "paquete", tmp_path / "pod", tmp_path / "salidas"
    (bundle / "benchid").mkdir(parents=True)
    (bundle / "benchid" / "x.txt").write_text("hola")
    local = replace(cfg, root=pod.as_posix())
    copy = (f"import pathlib, shutil; d = pathlib.Path('{pod.as_posix()}/salidas'); d.mkdir(); "
            f"shutil.copy('{pod.as_posix()}/benchid/x.txt', d / 'y.txt')")
    write = f'"{Path(sys.executable).as_posix()}" -c "{copy}"'
    from benchid.pod import LocalCloud

    run_session(local, LocalCloud(), lambda ep: LocalRemote(), bundle, out, Commands(None, write), "t")
    assert (out / "y.txt").read_text() == "hola"


def test_weights_download_while_the_environment_installs(cfg):
    started_download, order = threading.Event(), []
    lock = threading.Lock()

    def execute(argv):
        with lock:
            order.append(argv)
        if argv[1:2] == ["download"]:
            started_download.set()
        elif "torch" in " ".join(argv) and "--index-url" in argv:
            assert started_download.wait(5), "downloads did not start before the install finished"

    timings = bootstrap(cfg, Pilot.load(), "c0ffee", execute, pin=lambda hub, p: None)
    downloads = [a for a in order if a[1:2] == ["download"]]
    repos = {a[2] for a in downloads}
    assert {"Comfy-Org/Qwen-Image-Edit", "Comfy-Org/Qwen-Image", "Comfy-Org/HiDream-O1-Image"} <= repos
    assert {"Qwen/Qwen-Image", "Qwen/Qwen-Image-Edit", "HiDream-ai/HiDream-O1-Image"} <= repos
    assert order[0][0] == "sh" and "c0ffee" in order[0][2]
    assert order[1][-1] == cfg.hub_cli
    installs = [a for a in order if a[1:2] == ["install"]][1:]
    assert [a[2] for a in installs] == [cfg.torch[0], "-e", "-e"]
    assert set(timings) == {"base", "instalacion", "descarga", "total"}


def test_pod_paths_match_the_musubi_backend_settings(cfg):
    import tomllib

    pod = tomllib.loads((Path(__file__).parents[1] / "configs" / "musubi.toml").read_text(encoding="utf-8"))["pod"]
    assert pod["python"] == f"{cfg.root}/musubi-tuner/.venv/bin/python"
    assert pod["hub"] == f"{cfg.root}/hub"
    assert pod["python"] in pod_commands(cfg, ["nativos"], "musubi").run
