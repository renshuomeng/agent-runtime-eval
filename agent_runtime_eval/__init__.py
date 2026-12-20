"""Allow python -m from an uninstalled source checkout."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "src" / "agent_runtime_eval")]
