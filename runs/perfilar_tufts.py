import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from benchid.calibration import anchor_inputs
from benchid.identity import anchor
from benchid.paths import RESULTADOS, TUFTS
from benchid.sample import bank_ids, embeddings, excluded_ids, usable
from benchid.splits import view

OUT = RESULTADOS / "perfilamiento"
PAIR = (32, 48)


def read_photos(bank: set[int]):
    for z in sorted(TUFTS.glob("*/TD_RGB_*_Set[12].zip")):
        with zipfile.ZipFile(z) as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".jpg")):
                if int(name.split("/")[0]) in bank:
                    yield name, zf.read(name)


def photo_stats(bank: set[int]) -> list[dict]:
    rows = []
    for name, raw in read_photos(bank):
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        rows.append({
            "photo": name, "identity": int(name.split("/")[0]), "view": view(name).tag,
            "kind": view(name).tag[0], "height": bgr.shape[0], "width": bgr.shape[1],
            "saturation": float(hsv[..., 1].mean()), "brightness": float(hsv[..., 2].mean()),
            "md5": hashlib.md5(raw).hexdigest(),
        })
    return rows


def ages(bank: set[int]) -> dict[int, int]:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="antelopev2", allowed_modules=["detection", "genderage"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    found = {}
    for name, raw in read_photos(bank):
        if name.endswith("TD_RGB_E_1.jpg"):
            faces = app.get(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
            if faces:
                found[int(name.split("/")[0])] = int(max(faces, key=lambda f: f.det_score).age)
    return found


def summary(values: np.ndarray) -> dict:
    return {"min": float(values.min()), "p05": float(np.quantile(values, 0.05)),
            "mediana": float(np.median(values)), "max": float(values.max())}


def bank_profile(rows: list[dict], excluded: list[int]) -> dict:
    per_id = Counter(r["identity"] for r in rows)
    sizes = Counter((r["kind"], r["width"], r["height"]) for r in rows)
    dupes = [names for names in _group(rows, "md5").values() if len(names) > 1]
    return {
        "identidades": len(per_id), "fotos": len(rows), "excluidas": excluded,
        "fotos_por_identidad": {"min": min(per_id.values()), "max": max(per_id.values())},
        "por_tipo": dict(Counter(r["kind"] for r in rows)),
        "resoluciones": [{"tipo": k, "ancho": w, "alto": h, "fotos": n} for (k, w, h), n in sorted(sizes.items())],
        "duplicados_exactos": dupes,
    }


def _group(rows: list[dict], key: str) -> dict[str, list[str]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r["photo"])
    return groups


def color_profile(rows: list[dict]) -> dict:
    out = {}
    for kind in ("A", "E"):
        for field in ("saturation", "brightness"):
            by_id = defaultdict(list)
            for r in rows:
                if r["kind"] == kind:
                    by_id[r["identity"]].append(r[field])
            means = {i: float(np.mean(v)) for i, v in sorted(by_id.items())}
            values = np.array(list(means.values()))
            lowest = sorted(means.items(), key=lambda kv: kv[1])[:3]
            out[f"{field}_{kind}"] = {**summary(values), "mas_bajas": lowest, "por_identidad": means}
    return out


def detection_profile(d: dict, rows: list[dict]) -> dict:
    height = {r["photo"]: r["height"] for r in rows}
    views = np.array([view(p).tag for p in d["photo"]])
    groups = sorted(set(views), key=lambda v: (v[0], v))
    out = {}
    for v in groups:
        m = views == v
        det = d["detected"][m]
        scale = np.array([h / height[p] for p, h, ok in zip(d["photo"][m], d["box_h"][m], det) if ok])
        out[v] = {"fotos": int(m.sum()), "detectadas": int(det.sum()),
                  "confianza": summary(d["det_score"][m][det]) if det.any() else None,
                  "alto_rostro_sobre_alto_imagen": summary(scale) if len(scale) else None}
    failed = [str(p) for p in d["photo"][~d["detected"]]]
    lowest = sorted(((float(s), str(p)) for p, s, ok in zip(d["photo"], d["det_score"], d["detected"]) if ok))[:5]
    return {"por_vista": out, "sin_deteccion": failed, "confianza_mas_baja": lowest}


def same_person(d: dict) -> dict:
    views = [view(p) for p in d["photo"]]
    is_e = np.array([v.tag[0] == "E" for v in views])
    ids = sorted(set(int(i) for i in d["identity"]))
    a_e = {i: anchor(d["embedding"][is_e & (d["identity"] == i)]) for i in ids}
    a_a = {i: anchor(d["embedding"][~is_e & (d["identity"] == i)]) for i in ids}
    own = {i: float(a_e[i] @ a_a[i]) for i in ids}
    cross = max(float(a_e[i] @ a_a[j]) for i in ids for j in ids if i != j)
    better_other = [i for i in ids if max(float(a_e[i] @ a_a[j]) for j in ids if j != i) >= own[i]]
    return {"coseno_E_A_misma": summary(np.array(list(own.values()))),
            "mas_bajas": sorted(own.items(), key=lambda kv: kv[1])[:3],
            "coseno_E_A_distintas_max": cross, "se_parecen_mas_a_otra": better_other}


def closest_pair(d: dict) -> dict:
    gallery = {i: anchor(g) for i, g in anchor_inputs(d)[3].items()}
    out = {}
    for me, other in (PAIR, PAIR[::-1]):
        mine = d["embedding"][d["identity"] == me]
        out[str(me)] = {"con_su_ancla": float(np.mean(mine @ gallery[me])),
                        "con_el_ancla_de_la_otra": float(np.mean(mine @ gallery[other])),
                        "max_con_la_otra": float(np.max(mine @ gallery[other]))}
    return out


def figures(cifras: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    sat = cifras["color"]["saturation_A"]["por_identidad"]
    ids = list(sat)
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.bar(range(len(ids)), list(sat.values()),
           color=["#c0392b" if i in cifras["banco"]["excluidas"] else "#7f8c8d" for i in map(int, ids)])
    ax.set_xticks(range(len(ids)), ids, fontsize=6, rotation=90)
    ax.set_xlabel("Identidad")
    ax.set_ylabel("Saturación media (canal S, 0–255)")
    fig.tight_layout()
    fig.savefig(out / "P1-saturacion.png", dpi=200)

    det = cifras["deteccion"]["por_vista"]
    views = [v for v in det if det[v]["alto_rostro_sobre_alto_imagen"]]
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    med = [det[v]["alto_rostro_sobre_alto_imagen"]["mediana"] for v in views]
    lo = [det[v]["alto_rostro_sobre_alto_imagen"]["min"] for v in views]
    hi = [det[v]["alto_rostro_sobre_alto_imagen"]["max"] for v in views]
    ax.errorbar(range(len(views)), med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o", color="#2c3e50")
    ax.set_xticks(range(len(views)), views, fontsize=6, rotation=90)
    ax.set_ylabel("Alto del rostro / alto de la imagen")
    fig.tight_layout()
    fig.savefig(out / "P2-escala-rostro.png", dpi=200)
    plt.close("all")


def main() -> None:
    bank = set(bank_ids())
    excluded = excluded_ids()
    rows = photo_stats(bank)
    d = embeddings()
    cifras = {
        "banco": bank_profile(rows, excluded),
        "color": color_profile(rows),
        "deteccion": detection_profile(d, rows),
        "misma_persona_E_A": same_person({k: v[d["detected"]] for k, v in d.items()}),
        "pareja_mas_parecida": closest_pair(usable(d)),
        "edad_estimada_E1": ages(bank),
    }
    ages_found = cifras["edad_estimada_E1"]
    cifras["edad_estimada_resumen"] = {"identidades": len(ages_found), "min": min(ages_found.values()),
                                       "max": max(ages_found.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cifras.json").write_text(json.dumps(cifras, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    figures(cifras, OUT)
    b, c = cifras["banco"], cifras["color"]["saturation_A"]
    print(f"{b['identidades']} identidades, {b['fotos']} fotos ({b['por_tipo']}), "
          f"{b['fotos_por_identidad']['min']}-{b['fotos_por_identidad']['max']} por identidad")
    print(f"saturacion A: mas bajas {[(i, round(v, 1)) for i, v in c['mas_bajas']]}, mediana {c['mediana']:.1f}")
    print(f"sin deteccion {cifras['deteccion']['sin_deteccion']}; duplicados {len(b['duplicados_exactos'])}")
    print(f"E-A misma persona {cifras['misma_persona_E_A']['coseno_E_A_misma']}, "
          f"distintas max {cifras['misma_persona_E_A']['coseno_E_A_distintas_max']:.3f}")
    print(f"edad estimada {cifras['edad_estimada_resumen']}")


if __name__ == "__main__":
    main()
