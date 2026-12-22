import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Protocol, TypeVar

from benchid.hub import Pinned, download_argv, pin_main, pinned_for
from benchid.paths import CONFIGS
from benchid.plan import MODELS, Model, Pilot
from benchid.records import write_json

API = "https://api.runpod.io/v2"
DEAD = ("ERROR", "EXITED", "TERMINATED")
RUNPOD_ENV = "/etc/rp_environment"
TRANSIENT_HTTP = (429, 500, 502, 503, 504)
API_ATTEMPTS = 5
UNREACHABLE = (subprocess.CalledProcessError, OSError, tarfile.TarError)
POD_ONLY = ("*.safetensors", "*.tmp.*", "cache")
PULL_MARK = ".descarga"
Argv = list[str]
T = TypeVar("T")


@dataclass(frozen=True)
class PodConfig:
    image: str
    gpus: tuple[str, ...]
    cloud: str
    disk_gb: int
    max_hours: float
    root: str
    pull_minutes: float
    boot_minutes: float
    grace_minutes: float
    ssh_key: str
    hub_cli: str
    torch: tuple[str, ...]
    torch_index: str
    parallel_downloads: int
    poll_seconds: float
    offline_minutes: float
    phase_hours: Mapping[str, float]

    @classmethod
    def load(cls, configs: Path = CONFIGS) -> "PodConfig":
        raw = tomllib.loads((configs / "pod.toml").read_text(encoding="utf-8"))
        return cls(raw["imagen"], tuple(raw["gpus"]), raw["nube"], raw["disco_gb"], raw["horas_maximas"],
                   raw["raiz"], raw["minutos_entre_descargas"], raw["minutos_de_arranque"],
                   raw["minutos_de_gracia"], str(Path(raw["llave_ssh"]).expanduser()), raw["huggingface_hub"], tuple(raw["torch"]),
                   raw["indice_torch"], raw["descargas_simultaneas"], raw["segundos_entre_sondeos"],
                   raw["minutos_sin_conexion"], dict(raw["horas_por_fase"]))

    def for_phases(self, phases: Iterable[str]) -> "PodConfig":
        hours = sum(self.phase_hours.get(p, self.max_hours) for p in phases)
        return replace(self, max_hours=min(self.max_hours, hours))


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    user: str


@dataclass(frozen=True)
class Created:
    pod_id: str
    gpu: str
    usd_per_hour: float | None


class Cloud(Protocol):
    def create(self, cfg: PodConfig, name: str) -> Created: ...

    def endpoint(self, pod_id: str) -> Endpoint | None: ...

    def delete(self, pod_id: str) -> None: ...


class Remote(Protocol):
    def run(self, command: str) -> None: ...

    def start(self, command: str, log: str, rc: str) -> None: ...

    def status(self, rc: str) -> int | None: ...

    def push(self, local: Path, remote: str) -> None: ...

    def pull(self, remote: str, local: Path) -> None: ...


def stop_at(cfg: PodConfig, now: float) -> str:
    deadline = now + cfg.max_hours * 3600 + (cfg.boot_minutes + cfg.grace_minutes) * 60
    return datetime.fromtimestamp(deadline, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_body(cfg: PodConfig, name: str, gpu: str, stop: str) -> dict:
    return {"name": name, "image": cfg.image, "gpu": {"id": gpu, "count": 1}, "cloud": cfg.cloud,
            "disk": cfg.disk_gb, "ports": ["22/tcp"], "startSsh": True, "stopAt": stop}


class Runpod:
    def __init__(self, key: str, opener: Callable = urllib.request.urlopen,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> None:
        self.key, self.opener, self.clock, self.sleep = key, opener, clock, sleep

    def _call(self, method: str, path: str, body: dict | None = None) -> dict | None:
        attempts = 1 if method == "POST" else API_ATTEMPTS
        for attempt in range(1, attempts + 1):
            request = urllib.request.Request(
                f"{API}{path}", method=method, data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            try:
                with self.opener(request) as response:
                    raw = response.read()
                return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                if e.code not in TRANSIENT_HTTP or attempt == attempts:
                    raise
            except (urllib.error.URLError, OSError):
                if attempt == attempts:
                    raise
            self.sleep(5 * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def require_ssh_key(self, public_key: Path) -> None:
        mine = public_key.read_text(encoding="utf-8").split()[1]
        registered = (self._call("GET", "/account/ssh-keys") or {}).get("keys", [])
        if not any(key.split()[1:2] == [mine] for key in registered):
            raise RuntimeError(f"{public_key} is not registered in Runpod: pods would start without SSH")

    def create(self, cfg: PodConfig, name: str) -> Created:
        refused, stop = [], stop_at(cfg, self.clock())
        for gpu in cfg.gpus:
            try:
                pod = self._call("POST", "/pods", create_body(cfg, name, gpu, stop))
            except urllib.error.HTTPError as e:
                refused.append(f"{gpu}: HTTP {e.code} {e.read().decode(errors='replace')[:200]}")
                continue
            assert pod is not None
            return Created(pod["id"], gpu, pod.get("cost"))
        raise RuntimeError("no GPU accepted the pod: " + " | ".join(refused))

    def endpoint(self, pod_id: str) -> Endpoint | None:
        pod = self._call("GET", f"/pods/{pod_id}") or {}
        if pod.get("status") in DEAD:
            raise RuntimeError(f"{pod_id} is {pod['status']} before it ever ran")
        direct = (pod.get("ssh") or {}).get("direct")
        if pod.get("status") != "RUNNING" or not direct:
            return None
        return Endpoint(direct["host"], int(direct["port"]), direct["username"])

    def delete(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise


def detached(command: str, log: str, rc: str) -> str:
    q = shlex.quote
    body = f"( {command} ); echo $? > {q(rc)}.tmp && mv {q(rc)}.tmp {q(rc)}"
    return (f"[ -e {q(rc)}.inicio ] || {{ touch {q(rc)}.inicio && mkdir -p {q(str(PurePosixPath(log).parent))} && "
            f"setsid nohup sh -c {q(body)} > {q(log)} 2>&1 < /dev/null & }}")


def stage_results(out: Path, dest: Path) -> None:
    if out.exists():
        shutil.copytree(out, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*POD_ONLY, "*.png", "mlartifacts"))


def changed_since_last_pull(remote: str) -> str:
    skip = " ".join(f"! -name {shlex.quote(p)}" for p in POD_ONLY if p != "cache")
    newer = f"$( [ -e {PULL_MARK}.ultima ] && echo -newer {PULL_MARK}.ultima )"
    return (f"mkdir -p {shlex.quote(remote)} && cd {shlex.quote(remote)} && touch {PULL_MARK}.nueva && find . -type f {newer} {skip} "
            f"! -path '*/cache/*' ! -name '{PULL_MARK}.*' -print0 | tar --null -cf - -T -")


class Ssh:
    def __init__(self, endpoint: Endpoint, key: str) -> None:
        self.base = ["ssh", "-i", key, "-p", str(endpoint.port), "-o", "StrictHostKeyChecking=accept-new",
                     "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                     f"{endpoint.user}@{endpoint.host}"]

    def run(self, command: str) -> None:
        subprocess.run([*self.base, command], check=True)

    def start(self, command: str, log: str, rc: str) -> None:
        self.run(detached(command, log, rc))

    def status(self, rc: str) -> int | None:
        done = subprocess.run([*self.base, f"cat {shlex.quote(rc)} 2>/dev/null || true"],
                              capture_output=True, text=True, check=True).stdout.strip()
        return int(done) if done else None

    def push(self, local: Path, remote: str) -> None:
        q = shlex.quote(remote)
        proc = subprocess.Popen([*self.base, f"mkdir -p {q} && tar -C {q} -xf -"], stdin=subprocess.PIPE)
        assert proc.stdin is not None
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
            tar.add(local, arcname=".")
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, "push")

    def pull(self, remote: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen([*self.base, changed_since_last_pull(remote)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            tar.extractall(local, filter="data")
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, "pull")
        self.run(f"cd {shlex.quote(remote)} && mv {PULL_MARK}.nueva {PULL_MARK}.ultima")


class LocalCloud:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def create(self, cfg: PodConfig, name: str) -> Created:
        return Created(f"local-{name}", "local", None)

    def endpoint(self, pod_id: str) -> Endpoint | None:
        return Endpoint("localhost", 0, "local")

    def delete(self, pod_id: str) -> None:
        self.deleted.append(pod_id)


class LocalRemote:
    def __init__(self) -> None:
        self.running: dict[str, subprocess.Popen] = {}

    def run(self, command: str) -> None:
        subprocess.run(command, shell=True, check=True)

    def start(self, command: str, log: str, rc: str) -> None:
        if rc in self.running:
            return
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as sink:
            self.running[rc] = subprocess.Popen(command, shell=True, stdout=sink, stderr=subprocess.STDOUT)

    def status(self, rc: str) -> int | None:
        return self.running[rc].poll()

    def push(self, local: Path, remote: str) -> None:
        shutil.copytree(local, remote, dirs_exist_ok=True)

    def pull(self, remote: str, local: Path) -> None:
        shutil.copytree(remote, local, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*POD_ONLY))


def watchdog(max_hours: float) -> str:
    kill = (f"[ -f {RUNPOD_ENV} ] && . {RUNPOD_ENV}; "
            'curl -s -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" ' + API + "/pods/$RUNPOD_POD_ID")
    return f"setsid nohup sh -c {shlex.quote(f'sleep {round(max_hours * 3600)}; {kill}')} >/dev/null 2>&1 </dev/null &"


@dataclass
class Session:
    path: Path
    record: dict = field(default_factory=dict)

    def stage(self, name: str, start: float, end: float, **extra: object) -> None:
        self.record.setdefault("etapas", []).append({"etapa": name, "inicio": start, "fin": end, **extra})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.record)


@dataclass(frozen=True)
class Commands:
    prepare: str | None
    run: str
    watchdog: str | None = None


def pod_commands(cfg: PodConfig, phases: list[str], backend: str, models: Iterable[Model],
                 only: Model | None = None) -> Commands:
    root = cfg.root
    code, python = f"{root}/benchid", f"{root}/musubi-tuner/.venv/bin/python"
    pick = f" --modelo {only}" if only else ""
    return Commands(
        f"cd {code} && PYTHONPATH=src python3 runs/pod_preparar.py --modelos {' '.join(sorted(models))}",
        f"cd {code} && {python} runs/piloto.py {' '.join(phases)} --backend {backend}{pick} "
        f"--salidas {root}/salidas --fotos {root}/fotos",
        watchdog(cfg.max_hours),
    )


def warn(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@dataclass
class Link:
    cfg: PodConfig
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    tell: Callable[[str], None]

    def patiently(self, action: Callable[[], T], what: str) -> T:
        lost: float | None = None
        while True:
            try:
                return action()
            except UNREACHABLE as e:
                now = self.clock()
                lost = now if lost is None else lost
                if now - lost > self.cfg.offline_minutes * 60:
                    raise
                self.tell(f"{what}: sin conexion con el pod ({e}); reintento en {self.cfg.poll_seconds:g} s")
                self.sleep(self.cfg.poll_seconds)

    def run_detached(self, remote: Remote, stage: str, command: str, deadline: float) -> None:
        log, rc = f"{self.cfg.root}/salidas/sesiones/{stage}.log", f"{self.cfg.root}/{stage}.rc"
        self.patiently(lambda: remote.start(command, log, rc), stage)
        while (code := self.patiently(lambda: remote.status(rc), stage)) is None:
            if self.clock() > deadline:
                raise TimeoutError(f"{stage} still running after {self.cfg.max_hours:g} h")
            self.sleep(self.cfg.poll_seconds)
        if code:
            raise RuntimeError(f"{stage} exited with {code}; see salidas/sesiones/{stage}.log")


def run_session(
    cfg: PodConfig,
    cloud: Cloud,
    connect: Callable[[Endpoint], Remote],
    bundle: Path,
    out: Path,
    commands: Commands,
    name: str,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    tell: Callable[[str], None] = warn,
) -> dict:
    t0 = clock()
    created = cloud.create(cfg, name)
    session = Session(out / "sesiones" / f"{created.pod_id}.json",
                      {"pod": created.pod_id, "gpu": created.gpu, "usd_por_hora": created.usd_per_hour,
                       "horas_maximas": cfg.max_hours})
    session.stage("crear", t0, clock())
    root, remote_out = cfg.root, f"{cfg.root}/salidas"
    link, deadline = Link(cfg, clock, sleep, tell), t0 + cfg.max_hours * 3600
    try:
        t = clock()
        endpoint = cloud.endpoint(created.pod_id)
        while endpoint is None:
            if clock() - t > cfg.boot_minutes * 60:
                raise TimeoutError(f"{created.pod_id} not running after {cfg.boot_minutes} min")
            sleep(10)
            endpoint = cloud.endpoint(created.pod_id)
        session.stage("arranque", t, clock())
        remote = connect(endpoint)

        t = clock()
        link.patiently(lambda: remote.push(bundle, root), "subida")
        session.stage("subida", t, clock())
        if (timer := commands.watchdog) is not None:
            link.patiently(lambda: remote.run(timer), "temporizador")

        if commands.prepare:
            t = clock()
            link.run_detached(remote, "preparacion", commands.prepare, deadline)
            session.stage("preparacion", t, clock())

        t, done, failed_pulls = clock(), threading.Event(), []

        def pull_while_running() -> None:
            while not done.wait(cfg.pull_minutes * 60):
                try:
                    remote.pull(remote_out, out)
                except UNREACHABLE as e:
                    failed_pulls.append(clock())
                    tell(f"descarga periodica fallida ({e}); sigue la corrida")

        puller = threading.Thread(target=pull_while_running, daemon=True)
        puller.start()
        try:
            link.run_detached(remote, "corrida", commands.run, deadline)
        finally:
            done.set()
            puller.join()
            session.stage("corrida", t, clock(), descargas_fallidas=len(failed_pulls))
            t = clock()
            link.patiently(lambda: remote.pull(remote_out, out), "descarga")
            session.stage("descarga", t, clock())
    finally:
        t = clock()
        try:
            cloud.delete(created.pod_id)
        except Exception:
            tell(f"\n{'!' * 72}\nEL POD {created.pod_id} NO SE PUDO BORRAR Y SIGUE COBRANDO.\n"
                 f"Borralo a mano en https://console.runpod.io/pods. Si no, se detiene solo en stopAt "
                 f"({cfg.max_hours:g} h + arranque + gracia) y queda detenido sin cobrar GPU.\n{'!' * 72}")
            session.stage("eliminacion_fallida", t, clock(), segundos_totales=clock() - t0)
            raise
        session.stage("eliminacion", t, clock(), segundos_totales=clock() - t0)
    return session.record


def install_steps(cfg: PodConfig, musubi_commit: str) -> tuple[Argv, Argv, list[Argv]]:
    root = cfg.root
    musubi, venv = f"{root}/musubi-tuner", f"{root}/musubi-tuner/.venv/bin"
    apt = "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq"
    make_venv = f"python3 -m venv {musubi}/.venv"
    clone = ["sh", "-c", (f"{{ command -v git >/dev/null && command -v curl >/dev/null || {{ {apt} git curl; }}; }} && "
                          f"{{ test -d {musubi}/.git || git clone https://github.com/kohya-ss/musubi-tuner {musubi}; }} && "
                          f"git -C {musubi} checkout {musubi_commit} && "
                          f"{{ {make_venv} || {{ {apt} python3-venv && rm -rf {musubi}/.venv && {make_venv}; }}; }}")]
    hub_cli = [f"{venv}/pip", "install", cfg.hub_cli]
    rest = [
        [f"{venv}/pip", "install", *cfg.torch, "--index-url", cfg.torch_index],
        [f"{venv}/pip", "install", "-e", musubi],
        [f"{venv}/pip", "install", "-e", f"{root}/benchid[piloto]"],
    ]
    return clone, hub_cli, rest


def download_steps(cfg: PodConfig, pilot: Pilot, models: Iterable[Model], configs: Path = CONFIGS) -> list[Argv]:
    hf, hub, used = f"{cfg.root}/musubi-tuner/.venv/bin/hf", Path(cfg.root) / "hub", sorted(models)
    weights = [download_argv(hf, hub, w.repo, w.revision, [w.file])
               for m in used for w in pilot.weights[m].values()]
    pins = [download_argv(hf, hub, p.repo, p.revision, sorted(p.sha256))
            for m in used for p in pinned_for(m, configs)]
    return weights + pins


def bootstrap(
    cfg: PodConfig,
    pilot: Pilot,
    musubi_commit: str,
    execute: Callable[[Argv], object],
    models: Iterable[Model] = MODELS,
    configs: Path = CONFIGS,
    clock: Callable[[], float] = time.time,
    pin: Callable[[Path, Pinned], None] = pin_main,
) -> dict[str, float]:
    clone, hub_cli, rest = install_steps(cfg, musubi_commit)
    used = sorted(models)
    t0 = clock()
    execute(clone)
    execute(hub_cli)
    timings = {"base": clock() - t0}

    def install() -> None:
        t = clock()
        for argv in rest:
            execute(argv)
        timings["instalacion"] = clock() - t

    with ThreadPoolExecutor(max_workers=cfg.parallel_downloads + 1) as pool:
        installing = pool.submit(install)
        t = clock()
        list(pool.map(execute, download_steps(cfg, pilot, used, configs)))
        timings["descarga"] = clock() - t
        installing.result()
    for m in used:
        for p in pinned_for(m, configs):
            pin(Path(cfg.root) / "hub", p)
    timings["total"] = clock() - t0
    return timings
