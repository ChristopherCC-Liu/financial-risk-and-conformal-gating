"""Quantitative model-validation and uncertainty-quantification toolkit.

Scope notice (All Rights Reserved — non-open-source portfolio showcase):
Demonstrates foundational sequence-risk invariants, Murphy (1973) Brier
decomposition, and textbook split-conformal calibration mechanics on public
and synthetic series. Proprietary multi-asset volatility regime signals,
live risk-queue routing thresholds, and automated literature-audit agent
pipelines are intentionally withheld.
"""

from risk_validation.brier_calibration_audit import (
    HoldoutSealReport,
    ModelAuditMetrics,
    MurphyDecomposition,
    SpearmanWindowAudit,
    TemporalHoldoutSeal,
    VolatilityAuditReport,
    brier_score,
    murphy_brier_decomposition,
    roc_auc_score_exact,
    run_synthetic_volatility_calibration_demo,
    within_window_spearman_audit,
)
from risk_validation.conformal_gating import (
    CalibrationSizeSweepPoint,
    ComplianceDecision,
    ConformalSimulationSuite,
    CoverageKillSwitchMonitor,
    GateEvaluation,
    GroupCalibrationState,
    GroupConformalCalibrator,
    KillSwitchGroupStatus,
    ScenarioMetrics,
    binomial_kill_switch_false_alarm_prob,
    min_calibration_size,
    run_conformal_gating_simulation,
    split_conformal_quantile,
)
from risk_validation.sequence_risk import (
    SP500_DAMODARAN_2000_2024_CSV,
    SequenceRiskResult,
    load_sp500_reference_returns,
    sequence_risk_compare,
    simulate_sequence_risk,
)

__all__ = [
    # Sequence-of-returns risk
    "SP500_DAMODARAN_2000_2024_CSV",
    "SequenceRiskResult",
    "load_sp500_reference_returns",
    "simulate_sequence_risk",
    "sequence_risk_compare",
    # Brier calibration & rank auditing
    "MurphyDecomposition",
    "SpearmanWindowAudit",
    "HoldoutSealReport",
    "TemporalHoldoutSeal",
    "ModelAuditMetrics",
    "VolatilityAuditReport",
    "brier_score",
    "murphy_brier_decomposition",
    "roc_auc_score_exact",
    "within_window_spearman_audit",
    "run_synthetic_volatility_calibration_demo",
    # Split-conformal compliance gating
    "ComplianceDecision",
    "GroupCalibrationState",
    "GateEvaluation",
    "GroupConformalCalibrator",
    "KillSwitchGroupStatus",
    "CoverageKillSwitchMonitor",
    "ScenarioMetrics",
    "CalibrationSizeSweepPoint",
    "ConformalSimulationSuite",
    "min_calibration_size",
    "split_conformal_quantile",
    "binomial_kill_switch_false_alarm_prob",
    "run_conformal_gating_simulation",
]
