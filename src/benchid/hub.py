import tomllib
from dataclasses import dataclass
from pathlib import Path

from benchid.adherence import Snapshot, verify
from benchid.paths import CONFIGS
from benchid.plan import Model, Weight, require_commit


@dataclass(frozen=True)
class Pinned:
    repo: str
    revision: str
    sha256: dict[str, str]

    def __post_init__(self) -> None:
        require_commit(self.repo, self.revision)


def repo_dir(cache: Path, repo: str) -> Path:
    return cache / f"models--{repo.replace('/', '--')}"


def snapshot_dir(cache: Path, repo: str, revision: str) -> Path:
    return repo_dir(cache, repo) / "snapshots" / revision


def weight_path(cache: Path, weight: Weight) -> Path:
    return snapshot_dir(cache, weight.repo, weight.revision) / weight.file


def download_argv(hf: str, cache: Path, repo: str, revision: str, files: list[str]) -> list[str]:
    return [hf, "download", repo, *files, "--revision", revision, "--cache-dir", str(cache)]


def pin_main(cache: Path, pinned: Pinned) -> None:
    verify(Snapshot(pinned.repo, pinned.revision, snapshot_dir(cache, pinned.repo, pinned.revision), pinned.sha256))
    refs = repo_dir(cache, pinned.repo) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(pinned.revision, encoding="utf-8")


def offline_env(cache: Path) -> dict[str, str]:
    return {"HF_HUB_CACHE": str(cache), "HF_HUB_OFFLINE": "1"}


def pinned_for(model: Model, configs: Path = CONFIGS) -> tuple[Pinned, ...]:
    raw = tomllib.loads((configs / "musubi.toml").read_text(encoding="utf-8"))
    return tuple(Pinned(**p) for p in raw["hub"][model])
