import io
import json
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
from dataclasses import replace
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path

import pytest

from benchid.plan import MODELS, Pilot
from benchid.pod import (
    Commands,
    Endpoint,
    LocalRemote,
    PodConfig,
    Runpod,
    bootstrap,
    changed_since_last_pull,
    download_steps,
    pod_commands,
    run_session,
    stage_results,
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


def test_runpod_stops_the_pod_on_its_own_after_the_watchdog_deadline(cfg):
    api = FakeApi([{"id": "abc", "cost": 1.79}])
    Runpod("key", api, clock=lambda: 1_800_000_000.0).create(cfg, "piloto")
    deadline = 1_800_000_000 + cfg.max_hours * 3600 + (cfg.boot_minutes + cfg.grace_minutes) * 60
    expected = datetime.fromtimestamp(deadline, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert api.requests[0][2]["stopAt"] == expected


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


@pytest.mark.parametrize("status", ["ERROR", "EXITED", "TERMINATED"])
def test_a_pod_that_dies_while_booting_fails_at_once(status):
    with pytest.raises(RuntimeError, match=status):
        Runpod("key", FakeApi([{"status": status, "ssh": None}])).endpoint("abc")


def test_the_session_refuses_to_start_without_the_ssh_key_registered_in_runpod(tmp_path):
    public = tmp_path / "id_ed25519.pub"
    public.write_text("ssh-ed25519 AAAAmine yo@laptop\n")
    Runpod("key", FakeApi([{"keys": ["ssh-ed25519 AAAAmine otro-nombre"]}])).require_ssh_key(public)
    api = FakeApi([{"keys": ["ssh-ed25519 AAAAother x"]}])
    with pytest.raises(RuntimeError, match="not registered"):
        Runpod("key", api).require_ssh_key(public)
    assert api.requests == [("GET", "https://api.runpod.io/v2/account/ssh-keys", None)]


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
    def __init__(self, fail_on=None, polls_while_running=1, drops=0, pull_drops=0):
        self.calls, self.fail_on, self.started = [], fail_on, {}
        self.polls, self.drops, self.pull_drops = polls_while_running, drops, pull_drops

    def run(self, command):
        self.calls.append(("run", command))

    def start(self, command, log, rc):
        self.calls.append(("start", command))
        self.started[rc] = [self.polls, 1 if self.fail_on and self.fail_on in command else 0]

    def status(self, rc):
        if self.drops:
            self.drops -= 1
            raise subprocess.CalledProcessError(255, "ssh")
        left, code = self.started[rc]
        self.started[rc][0] -= 1
        return None if left > 0 else code

    def push(self, local, remote):
        self.calls.append(("push", remote))

    def pull(self, remote, local):
        self.calls.append(("pull", remote))
        if self.pull_drops:
            self.pull_drops -= 1
            raise subprocess.CalledProcessError(255, "ssh")


def test_a_session_records_every_stage_and_deletes_the_pod(cfg, tmp_path):
    remote = RecordingRemote()
    cloud = FakeCloud()
    commands = pod_commands(cfg, ["nativos"], "musubi", MODELS)
    record = run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, commands, "t", sleep=lambda s: None)
    assert [s["etapa"] for s in record["etapas"]] == [
        "crear", "arranque", "subida", "preparacion", "corrida", "descarga", "eliminacion"]
    assert cloud.deleted == ["pod1"]
    assert [c[0] for c in remote.calls] == ["push", "run", "start", "start", "pull"]
    assert "sleep 21600" in remote.calls[1][1] and "DELETE" in remote.calls[1][1]
    assert remote.calls[1][1].index("/etc/rp_environment") < remote.calls[1][1].index("curl")
    assert json.loads((tmp_path / "sesiones" / "pod1.json").read_text())["gpu"] == cfg.gpus[0]


def test_a_failed_run_still_pulls_the_results_and_deletes_the_pod(cfg, tmp_path):
    remote, cloud = RecordingRemote(fail_on="piloto.py"), FakeCloud(0)
    with pytest.raises(RuntimeError, match="corrida exited with 1"):
        run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, pod_commands(cfg, ["nativos"], "musubi", MODELS),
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
    copy = (f"import pathlib, shutil; d = pathlib.Path('{pod.as_posix()}/salidas'); d.mkdir(exist_ok=True); "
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
    assert pod["python"] in pod_commands(cfg, ["nativos"], "musubi", MODELS).run


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_the_run_survives_ssh_drops_shorter_than_the_offline_window(cfg, tmp_path):
    clock, said = Clock(), []
    remote, cloud = RecordingRemote(polls_while_running=3, drops=5), FakeCloud(0)
    run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, Commands(None, "x"), "t",
                clock=clock, sleep=clock.sleep, tell=said.append)
    assert cloud.deleted == ["pod1"] and len(said) == 5 and "sin conexion" in said[0]


def test_a_pod_unreachable_past_the_offline_window_is_given_up_and_deleted(cfg, tmp_path):
    clock = Clock()
    remote, cloud = RecordingRemote(drops=10**6), FakeCloud(0)
    with pytest.raises(subprocess.CalledProcessError):
        run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, Commands(None, "x"), "t",
                    clock=clock, sleep=clock.sleep, tell=lambda m: None)
    assert clock.now <= cfg.offline_minutes * 60 * 3 + cfg.poll_seconds * 3
    assert cloud.deleted == ["pod1"]


def test_a_run_longer_than_the_session_cap_times_out_and_the_pod_is_deleted(cfg, tmp_path):
    clock, cloud = Clock(), FakeCloud(0)
    with pytest.raises(TimeoutError):
        run_session(cfg, cloud, lambda ep: RecordingRemote(polls_while_running=10**9), tmp_path, tmp_path,
                    Commands(None, "x"), "t", clock=clock, sleep=clock.sleep)
    assert cloud.deleted == ["pod1"]


def test_a_failed_final_pull_is_retried_before_the_pod_is_deleted(cfg, tmp_path):
    clock, remote, cloud = Clock(), RecordingRemote(pull_drops=2), FakeCloud(0)
    run_session(cfg, cloud, lambda ep: remote, tmp_path, tmp_path, Commands(None, "x"), "t",
                clock=clock, sleep=clock.sleep, tell=lambda m: None)
    assert [c[0] for c in remote.calls].count("pull") == 3 and cloud.deleted == ["pod1"]


def test_a_failed_periodic_pull_does_not_stop_the_run(cfg, tmp_path):
    fast = replace(cfg, pull_minutes=0.0005, poll_seconds=0.05)
    remote, said = RecordingRemote(polls_while_running=6, pull_drops=1), []
    record = run_session(fast, FakeCloud(0), lambda ep: remote, tmp_path, tmp_path, Commands(None, "x"), "t",
                         tell=said.append)
    assert any("descarga periodica fallida" in m for m in said)
    assert next(s for s in record["etapas"] if s["etapa"] == "corrida")["descargas_fallidas"] >= 1


class StubbornCloud(FakeCloud):
    def delete(self, pod_id):
        raise urllib.error.URLError("down")


def test_a_pod_that_cannot_be_deleted_is_announced_loudly(cfg, tmp_path):
    said = []
    with pytest.raises(urllib.error.URLError):
        run_session(cfg, StubbornCloud(0), lambda ep: RecordingRemote(), tmp_path, tmp_path, Commands(None, "x"),
                    "t", sleep=lambda s: None, tell=said.append)
    assert "pod1" in said[-1] and "SIGUE COBRANDO" in said[-1]
    stages = json.loads((tmp_path / "sesiones" / "pod1.json").read_text())["etapas"]
    assert stages[-1]["etapa"] == "eliminacion_fallida"


def test_idempotent_api_calls_retry_transient_failures_and_creation_does_not(cfg):
    waits = []
    api = FakeApi([503, 502, None])
    Runpod("key", api, sleep=waits.append).delete("abc")
    assert [r[0] for r in api.requests] == ["DELETE"] * 3 and waits == [5, 10]
    with pytest.raises(urllib.error.HTTPError):
        Runpod("key", FakeApi([503] * 5), sleep=lambda s: None).delete("abc")
    Runpod("key", FakeApi([404]), sleep=lambda s: None).delete("gone")
    with pytest.raises(urllib.error.HTTPError):
        Runpod("key", FakeApi([401]), sleep=lambda s: None).endpoint("abc")
    single = replace(cfg, gpus=cfg.gpus[:1])
    api = FakeApi([503])
    with pytest.raises(RuntimeError, match="no GPU"):
        Runpod("key", api, sleep=lambda s: None).create(single, "p")
    assert len(api.requests) == 1


def test_a_phase_cap_only_ever_lowers_the_session_cap(cfg):
    assert cfg.for_phases(["humo"]).max_hours == cfg.phase_hours["humo"] < cfg.max_hours
    assert cfg.for_phases(["captions"]).max_hours == cfg.max_hours
    assert cfg.for_phases(["humo", "nativos"]).max_hours == cfg.max_hours


@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs setsid, as on the pod")
def test_a_detached_command_outlives_its_launcher_and_reports_its_exit_code(tmp_path):
    from benchid.pod import detached

    root = tmp_path.as_posix()
    rc, log = f"{root}/corrida.rc", f"{root}/salidas/sesiones/corrida.log"
    subprocess.run(["sh", "-c", detached("echo hola; sleep 1; exit 3", log, rc)], check=True, timeout=5)
    assert not Path(rc).exists()
    subprocess.run(["sh", "-c", detached("echo otra; exit 0", log, rc)], check=True, timeout=5)
    for _ in range(100):
        if Path(rc).exists():
            break
        time.sleep(0.1)
    assert Path(rc).read_text().strip() == "3"
    assert Path(log).read_text().strip() == "hola"


def test_a_session_downloads_only_the_weights_of_the_models_it_runs(cfg):
    pilot = Pilot.load()
    repos = {a[2] for a in download_steps(cfg, pilot, ["hidream"])}
    assert repos == {"Comfy-Org/HiDream-O1-Image", "HiDream-ai/HiDream-O1-Image"}
    order = []
    bootstrap(cfg, pilot, "c0ffee", order.append, ["qwen"], pin=lambda hub, p: None)
    assert not any("HiDream" in a[2] for a in order if a[1:2] == ["download"])


def test_the_pod_commands_carry_the_models_to_prepare_and_the_model_to_run(cfg):
    commands = pod_commands(cfg, ["captions"], "musubi", ["qwen"], "qwen")
    assert commands.prepare is not None and commands.prepare.endswith("pod_preparar.py --modelos qwen")
    assert "runs/piloto.py captions --backend musubi --modelo qwen " in commands.run
    assert "--modelo" not in pod_commands(cfg, ["captions"], "musubi", MODELS).run


def seed_outputs(root):
    for name in ["imagenes/a.png", "imagenes/a.json", "mlflow.db", "mlartifacts/a.png", "entrenamientos/t/resultado.json",
                 "entrenamientos/t/lora.safetensors", "entrenamientos/t/cache/x.npz", "imagenes/b.tmp.png"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")


def files(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_checkpoints_cache_and_partial_images_never_leave_the_pod(tmp_path):
    seed_outputs(tmp_path / "pod")
    LocalRemote().pull((tmp_path / "pod").as_posix(), tmp_path / "laptop")
    assert files(tmp_path / "laptop") == {"imagenes/a.png", "imagenes/a.json", "mlflow.db", "mlartifacts/a.png",
                                          "entrenamientos/t/resultado.json"}


def test_a_new_session_gets_the_records_but_no_images_or_checkpoints(tmp_path):
    seed_outputs(tmp_path / "laptop")
    stage_results(tmp_path / "laptop", tmp_path / "paquete")
    assert files(tmp_path / "paquete") == {"imagenes/a.json", "mlflow.db", "entrenamientos/t/resultado.json"}


@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs GNU find and tar, as on the pod")
def test_each_pull_from_the_pod_sends_only_what_changed_since_the_last_one(tmp_path):
    root = tmp_path / "salidas"

    def pull():
        out = subprocess.run(["sh", "-c", changed_since_last_pull(root.as_posix())], capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(out.stdout), mode="r|") as tar:
            names = {m.name for m in tar if m.isfile()}
        subprocess.run(["sh", "-c", f"cd {root.as_posix()} && mv .descarga.nueva .descarga.ultima"], check=True)
        return names

    assert pull() == set()
    seed_outputs(root)
    assert pull() == {"./imagenes/a.png", "./imagenes/a.json", "./mlflow.db", "./mlartifacts/a.png",
                      "./entrenamientos/t/resultado.json"}
    time.sleep(0.05)
    (root / "mlflow.db").write_text("y")
    (root / "imagenes" / "c.png").write_text("z")
    assert pull() == {"./mlflow.db", "./imagenes/c.png"}
    assert pull() == set()
