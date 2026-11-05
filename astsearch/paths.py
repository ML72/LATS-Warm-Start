"""Project paths. Every artifact lives under results/, which is gitignored."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRACES = RESULTS / "traces"
PLOTS = RESULTS / "plots"
DIAGRAMS = RESULTS / "diagrams"
REPORTS = RESULTS / "reports"
RULES = RESULTS / "rules"
LLM_CACHE = RESULTS / "cache" / "llm_cache.sqlite"
