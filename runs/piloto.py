import argparse
from pathlib import Path

from benchid.backends import FakeBackend, TuftsBackend
from benchid.musubi import MusubiBackend, Settings
from benchid.plan import MODELS, Pilot
from benchid.runner import BudgetExhausted, Runner
from benchid.splits import tufts_split
from benchid.tracking import Tracker

BACKENDS = {
    "falso": lambda pilot: FakeBackend(),
    "tufts": lambda pilot: TuftsBackend(),
    "musubi": lambda pilot: MusubiBackend(Settings.load(pilot)),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fases", nargs="+")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--salidas", type=Path, default=Path("salidas"))
    parser.add_argument("--fotos", type=Path, default=Path("salidas/fotos"))
    parser.add_argument("--modelo", choices=MODELS)
    args = parser.parse_args()

    pilot = Pilot.load()
    backend = BACKENDS[args.backend](pilot)
    runner = Runner(
        pilot, backend, args.salidas, tufts_split, args.fotos,
        Tracker(args.salidas, pilot.usd_per_hour),
    )
    try:
        for name in args.fases:
            phase = pilot.phase(name)
            phase = phase.only(args.modelo) if args.modelo else phase
            print(f"{name}: {len(phase.trains)} entrenamientos, {len(phase.gens)} imagenes")
            runner.run(phase)
    except BudgetExhausted as stop:
        raise SystemExit(f"stopped: {stop}") from None
    print(f"gasto acumulado USD {runner.spent_usd():.2f}")


if __name__ == "__main__":
    main()
