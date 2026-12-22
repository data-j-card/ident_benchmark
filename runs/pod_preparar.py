import argparse
import subprocess
import tomllib
from pathlib import Path

from benchid.paths import CONFIGS
from benchid.plan import MODELS, Pilot
from benchid.pod import PodConfig, bootstrap
from benchid.records import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", nargs="+", choices=MODELS, required=True)
    args = parser.parse_args()
    cfg = PodConfig.load()
    commit = tomllib.loads((CONFIGS / "piloto.toml").read_text(encoding="utf-8"))["musubi"]["commit"]
    timings = bootstrap(cfg, Pilot.load(), commit, lambda argv: subprocess.run(argv, check=True), args.modelos)
    dest = Path(cfg.root) / "salidas" / "sesiones"
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "preparacion.json", timings)
    print({k: round(v) for k, v in timings.items()})


if __name__ == "__main__":
    main()
