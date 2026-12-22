"""Every tunable setting lives here instead of being repeated across 22 scripts."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    root: Path = Path(__file__).resolve().parent.parent
    season: int = 2026
    form_window: int = 5          # how many previous races count as "recent form"
    min_train_races: int = 5      # races needed before the first back-test prediction
    gap_cap_pct: float = 7.0      # 107% rule: laps slower than this are "no real time"
    champion: str = "logistic"    # model that gets deployed ("logistic" or "xgboost")
    min_picks_per_race: float = 1.0   # deployment gate: average correct podium picks
    seed: int = 42

    @property
    def raw(self): return self.root / "data" / "raw"
    @property
    def incoming(self): return self.root / "data" / "incoming"
    @property
    def bronze(self): return self.root / "data" / "bronze"
    @property
    def silver(self): return self.root / "data" / "silver"
    @property
    def gold(self): return self.root / "data" / "gold"
    @property
    def build(self): return self.root / "build"
