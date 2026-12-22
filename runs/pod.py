import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from benchid.paths import REPO, TUFTS
from benchid.plan import MODELS, Pilot
from benchid.pod import (
    Commands,
    LocalCloud,
    LocalRemote,
    PodConfig,
    Runpod,
    Ssh,
    pod_commands,
    run_session,
    stage_results,
)
from benchid.splits import stage_inputs


def bundle(dest: Path, identities: list[str], out: Path) -> None:
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    for name in tracked.splitlines():
        target = dest / "benchid" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    stage_inputs(identities, TUFTS, dest / "fotos")
    stage_results(out, dest / "salidas")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fases", nargs="+")
    parser.add_argument("--backend", default="musubi")
    parser.add_argument("--salidas", type=Path, default=Path("salidas"))
    parser.add_argument("--modelo", choices=MODELS)
    parser.add_argument("--simular", action="store_true")
    args = parser.parse_args()

    pilot, cfg = Pilot.load(), PodConfig.load().for_phases(args.fases)
    phases = [pilot.phase(f) for f in args.fases]
    phases = [p.only(args.modelo) for p in phases] if args.modelo else phases
    models = frozenset().union(*(p.models for p in phases))
    if not models:
        sys.exit(f"{' '.join(args.fases)} no tiene trabajos para {args.modelo}")
    identities = sorted({j.identity for p in phases for j in (*p.trains, *p.gens)}, key=int)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "paquete"
        bundle(staged, identities, args.salidas)
        if args.simular:
            remote_root = Path(tmp) / "pod"
            cfg = replace(cfg, root=remote_root.as_posix())
            code = f"{cfg.root}/benchid"
            commands = Commands(None, f"cd {code} && {Path(sys.executable).as_posix()} runs/piloto.py "
                                      f"{' '.join(args.fases)} --backend falso{f' --modelo {args.modelo}' if args.modelo else ''} "
                                      f"--salidas {cfg.root}/salidas "
                                      f"--fotos {cfg.root}/fotos")
            cloud, connect = LocalCloud(), lambda endpoint: LocalRemote()
        else:
            commands = pod_commands(cfg, args.fases, args.backend, models, args.modelo)
            if not (key := os.environ.get("RUNPOD_API_KEY")):
                sys.exit("RUNPOD_API_KEY no esta definida en este entorno")
            runpod = Runpod(key)
            runpod.require_ssh_key(Path(f"{cfg.ssh_key}.pub"))
            cloud, connect = runpod, lambda endpoint: Ssh(endpoint, cfg.ssh_key)
        print(f"modelos: {', '.join(sorted(models))}; tope de la sesion: {cfg.max_hours:g} h", flush=True)
        record = run_session(cfg, cloud, connect, staged, args.salidas, commands, name="benchid-" + "-".join([*args.fases, *([args.modelo] if args.modelo else [])]))
    for stage in record["etapas"]:
        print(f"{stage['etapa']:<12} {stage['fin'] - stage['inicio']:8.1f} s")
    print(f"sesion {record['pod']}: {record['etapas'][-1]['segundos_totales']:.1f} s de punta a punta")


if __name__ == "__main__":
    main()
