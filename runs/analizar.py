import argparse
import json
from dataclasses import asdict
from pathlib import Path

from benchid.analysis import (
    REFERENCES,
    arm_rate,
    candidates,
    clustering,
    cost_plane,
    detectable_effect,
    detection,
    difference_sd,
    load_run,
    match_rate_effect,
    pair,
    repeat_spread,
    similarity_effect,
)
from benchid.measurement import frozen
from benchid.plan import MODELS, Pilot
from benchid.records import write_json


def ci(e) -> str:
    return f"{e.point:+.4f} [{e.low:+.4f}; {e.high:+.4f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--salidas", type=Path, default=Path("salidas"))
    parser.add_argument("--margen", type=float, default=None)
    args = parser.parse_args()

    pilot, point = Pilot.load(), frozen()
    images, trainings = load_run(args.salidas, pilot.families)
    backends = sorted({im.backend for im in images})
    report: dict = {"backends": backends, "tau": point.tau, "control": point.control, "margen": args.margen,
                    "brazos": []}
    print(f"backend {', '.join(backends)} | tau* = {point.tau:.4f}, control positivo = {point.control:.4f}, "
          f"{len(images)} imagenes")

    for model in MODELS:
        variants = sorted({im.variant for im in images if im.model == model} - {REFERENCES})
        for variant in variants:
            lora, ref = pair(images, model, variant)
            if not ref:
                continue
            sim, rate = similarity_effect(lora, ref), match_rate_effect(lora, ref, point.tau)
            families = {
                fam: similarity_effect([im for im in lora if im.family == fam], [im for im in ref if im.family == fam])
                for fam in sorted({im.family for im in lora})
            }
            costs = {
                "lora": cost_plane(lora, [t for t in trainings if t.model == model and t.variant == variant],
                                   point.tau),
                "referencias": cost_plane(ref, [], point.tau),
            }
            sd = difference_sd(sim)
            print(f"\n{model} | LoRA {variant} frente a referencias | {sim.t.n_identities} identidades")
            print(f"  Delta s_id   t: {ci(sim.t)}   bootstrap: {ci(sim.bootstrap)}   celdas fuera {sim.dropped_cells}")
            print(f"  Delta R(tau) t: {ci(rate.t)}   bootstrap: {ci(rate.bootstrap)}")
            for arm, ims in (("lora", lora), ("referencias", ref)):
                det, clu = detection(ims), clustering(ims)
                r = arm_rate(ims, point.tau)
                print(f"  {arm:<12} R(tau)={r:.3f}  sin rostro {det.without_face}/{det.images} {det.identities_affected}"
                      f"  ICC={clu.icc:.3f} [{clu.low:.3f}; {clu.high:.3f}] efecto de diseno {clu.design_effect:.2f}")
            for fam, eff in families.items():
                print(f"  familia {fam:<16} Delta s_id {ci(eff.t)}")
            for arm, c in costs.items():
                plane = " ".join(f"{p.identity}:({p.gpu_seconds / max(p.accepted, 1):.0f}s, {p.fidelity:.3f})"
                                 if p.fidelity is not None else f"{p.identity}:(sin rostro)" for p in c.points)
                print(f"  costo {arm:<12} {c.seconds_per_image:.1f} s GPU por imagen, "
                      f"{c.seconds_per_accepted:.1f} s por imagen sobre tau* | plano {plane}")
            if sd is not None:
                print(f"  efecto minimo detectable (80 %): G=30 {detectable_effect(sd, 30):.4f}, "
                      f"G=50 {detectable_effect(sd, 50):.4f}")
            report["brazos"].append({"modelo": model, "variante": variant, "similitud": asdict(sim),
                                     "tasa": asdict(rate), "familias": {f: asdict(e) for f, e in families.items()},
                                     "costo": {a: asdict(c) for a, c in costs.items()}, "sd_diferencias": sd})

    print("\nseleccion del LoRA (orden: control positivo, piso de adherencia, s_id)")
    selection = candidates(images, point.control, args.margen)
    for c in selection:
        print(f"  {c.model:<8} {c.variant:<40} R(control)={c.r_control:.3f}  vqa={c.vqa}  ref={c.vqa_reference}"
              f"  s_id={c.s_id:.4f}  piso={c.above_floor}")
    spread = repeat_spread(images)
    print(f"variacion de VQAScore entre repeticiones del brazo de referencias (DE media por celda): {spread}")
    report["seleccion"] = [asdict(c) for c in selection]
    report["variacion_repeticiones"] = spread

    dest = args.salidas / "analisis"
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "resumen.json", json.loads(json.dumps(report, default=float)))
    print(f"\nresumen en {dest / 'resumen.json'}")


if __name__ == "__main__":
    main()
