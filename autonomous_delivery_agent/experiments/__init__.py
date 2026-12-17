"""Experiment harness: scenarios, metrics, ablation, failure analysis."""
from .metrics import mean_ci, wilson
from .scenarios import generate_scenarios
from .ablation import run_ablation
from .failure import classify_failures

__all__ = ["mean_ci", "wilson", "generate_scenarios", "run_ablation", "classify_failures"]