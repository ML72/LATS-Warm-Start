"""Project paths. Every artifact lives under results/, which is gitignored."""
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DIAGRAMS = RESULTS / "diagrams"
REPORTS = RESULTS / "reports"
DATA = RESULTS / "data"
LLM_CACHE = RESULTS / "cache" / "llm_cache.sqlite"
DEFAULT_RUN = "main"


@dataclass(frozen=True)
class Run:
    """One comparable set of results. `preliminary` is the frozen record of the first experiments."""
    name: str = DEFAULT_RUN

    @property
    def root(self) -> Path:
        return RESULTS / self.name

    @property
    def traces(self) -> Path:
        return self.root / "traces"

    def seed_traces(self, prefix: str) -> list[Path]:
        """The `{prefix}_s{seed}.jsonl` files. A bare `_s*` glob would also match a longer condition name."""
        return sorted(p for p in self.traces.glob(f"{prefix}_s*.jsonl") if re.fullmatch(rf"{re.escape(prefix)}_s\d+", p.stem))

    @property
    def plots(self) -> Path:
        return self.root / "plots"

    @property
    def rules(self) -> Path:
        return self.root / "rules"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @property
    def audit(self) -> Path:
        return self.root / "audit.json"
