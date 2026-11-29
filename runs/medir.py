import argparse
from pathlib import Path

import cv2
import numpy as np

from benchid.embed import MODEL, Embedder
from benchid.measurement import aggregate, frozen, gallery_anchors, measure_run, read_run
from benchid.sample import embeddings, usable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--salidas", type=Path, default=Path("salidas"))
    args = parser.parse_args()

    point = frozen()
    embedder = Embedder()
    embed = lambda p: embedder(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR))
    measured = measure_run(args.salidas, embed, gallery_anchors(usable(embeddings())), MODEL)
    print(f"{measured} imagenes medidas en {args.salidas / 'mediciones'}")
    print(f"tau* = {point.tau:.4f} (FAR {point.far:.0e}), techo de sesion {point.ceiling:.4f}")
    print(f"{'configuracion':<40} {'n':>5} {'deteccion':>10} {'R(tau*)':>8}  R por identidad")
    for c in aggregate(read_run(args.salidas), point.tau):
        per = " ".join(f"{i}:{r:.2f}" for i, r in c.r_by_identity.items())
        print(f"{c.config:<40} {c.n:>5} {c.detection_rate:>10.3f} {c.r:>8.3f}  {per}")


if __name__ == "__main__":
    main()
