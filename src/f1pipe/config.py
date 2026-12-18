from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RaceConfig:
    round: int
    slug: str
    event_name: str
    season: int
    sessions: list[str]
    qualifying: dict[str, float]
    grid_penalties: dict[str, int] = field(default_factory=dict)
    weather: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    legacy_script: str = ""

    @property
    def key(self) -> str:
        return f"{self.round:02d}_{self.slug}"


def load_settings(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "settings.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["driver_team"] = {d: team for team, ds in settings["teams"].items() for d in ds}
    return settings


def list_races(settings: dict) -> list[str]:
    return sorted(p.stem for p in (ROOT / settings["paths"]["races"]).glob("*.yaml"))


def load_race(key: str, settings: dict) -> RaceConfig:
    races_dir = ROOT / settings["paths"]["races"]
    matches = [p for p in races_dir.glob("*.yaml") if p.stem == key or p.stem.split("_", 1)[1] == key]
    if not matches:
        raise SystemExit(f"Unknown race '{key}'. Available: {', '.join(list_races(settings))}")
    data = yaml.safe_load(matches[0].read_text(encoding="utf-8"))
    return RaceConfig(**data)
