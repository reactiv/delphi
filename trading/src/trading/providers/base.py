"""Sport provider protocol and shared data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, runtime_checkable


@dataclass
class TeamInfo:
    """Team display info for a game prediction."""
    name: str
    abbr: str
    rating: float = 1500.0  # Elo or equivalent


@dataclass
class Component:
    """A single model component for the breakdown display."""
    label: str
    value: float


@dataclass
class GamePrediction:
    """Sport-generic game prediction returned by providers."""
    game_id: str
    date: str           # ISO datetime or date string
    status: str         # "scheduled", "completed", "in_progress"
    venue: str
    team1: TeamInfo     # Home / batting first
    team2: TeamInfo     # Away / bowling first
    team1_win_prob: float
    team2_win_prob: float
    components: list[Component] = field(default_factory=list)
    confidence: str = "full"  # "full", "partial", "low"
    result: str = ""    # "team1", "team2", "" (unknown)
    extra: dict = field(default_factory=dict)


@dataclass
class CalibrationBin:
    """One bin of a calibration plot."""
    predicted: float    # bin center (e.g. 0.55)
    actual: float       # observed win rate in this bin
    count: int


@dataclass
class AnalysisData:
    """Model performance metrics returned by get_analysis()."""
    auc: float
    log_loss: float | None
    n_predictions: int
    date_range: tuple[str, str]
    calibration_bins: list[CalibrationBin]
    recent_accuracy: list[dict] = field(default_factory=list)
    edge_vs_market: list[dict] | None = None


@runtime_checkable
class SportProvider(Protocol):
    """Interface that each sport must implement."""

    sport_name: str   # Display name: "MLB", "T20 Cricket"
    sport_slug: str   # URL slug: "mlb", "cricket"
    team1_label: str  # "Home", "Bat First"
    team2_label: str  # "Away", "Bowl First"

    def load(self) -> None:
        """Load model state and lookup data. Called once at startup."""
        ...

    def is_loaded(self) -> bool:
        """Whether the provider has loaded state and can serve predictions."""
        ...

    def state_info(self) -> dict:
        """Return model metadata (built_at, num_teams, etc.)."""
        ...

    def get_predictions(self, target_date: date) -> list[GamePrediction]:
        """Return predictions for all games on the given date."""
        ...

    def get_available_dates(self) -> tuple[date | None, date | None]:
        """Return (earliest, latest) dates with available predictions."""
        ...

    def refresh(self) -> None:
        """Rebuild model state from latest data."""
        ...

    def get_analysis(self) -> AnalysisData | None:
        """Return model performance metrics for the analysis page."""
        ...
