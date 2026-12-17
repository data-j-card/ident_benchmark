import json
import tomllib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from benchid.adherence import Snapshot, verify
from benchid.paths import CONFIGS
from benchid.plan import Model, Weight, require_commit

HUB_API = "https://huggingface.co/api/models"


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


def hub_main(repo: str) -> str:
    request = urllib.request.Request(f"{HUB_API}/{repo}/revision/main", headers={"User-Agent": "benchid"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())["sha"]


def pin_main(cache: Path, pinned: Pinned, remote_main: Callable[[str], str] = hub_main) -> None:
    verify(Snapshot(pinned.repo, pinned.revision, snapshot_dir(cache, pinned.repo, pinned.revision), pinned.sha256))
    main = remote_main(pinned.repo)
    if main != pinned.revision:
        raise ValueError(f"{pinned.repo}: main moved to {main}, pinned {pinned.revision}")
    refs = repo_dir(cache, pinned.repo) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(pinned.revision, encoding="utf-8")


def hub_env(cache: Path) -> dict[str, str]:
    return {"HF_HUB_CACHE": str(cache)}


def pinned_for(model: Model, configs: Path = CONFIGS) -> tuple[Pinned, ...]:
    raw = tomllib.loads((configs / "musubi.toml").read_text(encoding="utf-8"))
    return tuple(Pinned(**p) for p in raw["hub"][model])
