import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

INPUT_VIEWS = ("E1", "E2", "E4", "A2", "A6")
REFERENCE_ORDER = ("E1", "A2", "A6", "E2", "E4")
ROW = 1

_PHOTO = re.compile(r"TD_RGB_(?:E_(?P<expression>\d)|A_(?P<row>\d)_(?P<column>\d))\.jpg$")


@dataclass(frozen=True)
class View:
    tag: str
    row: int

    @property
    def is_input(self) -> bool:
        return self.tag in INPUT_VIEWS and self.row in (0, ROW)

    @property
    def in_gallery_column(self) -> bool:
        return self.tag.startswith("A") and self.tag not in INPUT_VIEWS

    @property
    def is_gallery(self) -> bool:
        return self.in_gallery_column and self.row == ROW


def view(photo: str) -> View:
    m = _PHOTO.search(photo)
    if m is None:
        raise ValueError(f"not a Tufts RGB photo: {photo}")
    if m["expression"]:
        return View(f"E{m['expression']}", 0)
    return View(f"A{m['column']}", int(m["row"]))


@dataclass(frozen=True)
class Split:
    identity: str
    inputs: tuple[str, ...]
    gallery: tuple[str, ...]


def split_by_angle(identity: str, photos: list[str]) -> Split:
    by_tag = {v.tag: p for p in photos if (v := view(p)).row in (0, ROW)}
    missing = [t for t in INPUT_VIEWS if t not in by_tag]
    if missing:
        raise ValueError(f"{identity}: missing input photos {missing}")
    gallery = tuple(p for _, p in sorted(by_tag.items()) if view(p).is_gallery)
    if not gallery:
        raise ValueError(f"{identity}: no gallery left")
    return Split(identity, tuple(by_tag[t] for t in INPUT_VIEWS), gallery)


def tufts_photos(identity: str) -> list[str]:
    return [f"{identity}/TD_RGB_E_{k}.jpg" for k in range(1, 6)] + [
        f"{identity}/TD_RGB_A_{r}_{c}.jpg" for r in range(1, 5) for c in range(9)
    ]


def tufts_split(identity: str) -> Split:
    return split_by_angle(identity, tufts_photos(identity))


def references(split: Split, r: int) -> tuple[str, ...]:
    if not 0 < r <= len(split.inputs):
        raise ValueError(f"{split.identity}: need 0 < r <= {len(split.inputs)}")
    by_tag = {view(p).tag: p for p in split.inputs}
    return tuple(by_tag[t] for t in REFERENCE_ORDER[:r])


def tufts_zips(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for z in sorted(root.glob("*/TD_RGB_*.zip")):
        with zipfile.ZipFile(z) as zf:
            index.update(dict.fromkeys(zf.namelist(), z))
    return index


def stage_inputs(identities: list[str], root: Path, dest: Path) -> int:
    zips = tufts_zips(root)
    staged = 0
    for identity in identities:
        for name in tufts_split(identity).inputs:
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zips[name]) as zf:
                target.write_bytes(zf.read(name))
            staged += 1
    return staged
