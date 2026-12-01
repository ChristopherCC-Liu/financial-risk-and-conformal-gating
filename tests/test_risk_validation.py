"""Comprehensive unit, invariant, and defensive-guard test suite."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from risk_validation import (
    ComplianceDecision,
    CoverageKillSwitchMonitor,
    GroupConformalCalibrator,
    TemporalHoldoutSeal,
    binomial_kill_switch_false_alarm_prob,
    brier_score,
    load_sp500_reference_returns,
    min_calibration_size,
    murphy_brier_decomposition,
    roc_auc_score_exact,
    run_conformal_gating_simulation,
    run_synthetic_volatility_calibration_demo,
    sequence_risk_compare,
    simulate_sequence_risk,
    split_conformal_quantile,
    within_window_spearman_audit,
)


# ---------------------------------------------------------------------------
# Module 1: Sequence-of-Returns Risk Tests
# ---------------------------------------------------------------------------


def test_sequence_risk_sp500_reference_4pct_and_0pct_exact():
    """Verify Damodaran 2000-2024 S&P 500 reference metrics and control invariant."""
    returns = load_sp500_reference_returns()
    assert len(returns) == 25
    assert list(returns.index) == list(range(2000, 2025))

    res_4pct = simulate_sequence_risk(returns, withdrawal_rate=0.04, initial_wealth=100_000)
    assert round(res_4pct.mean_return * 100.0, 2) == 9.25
    assert round(res_4pct.sample_std * 100.0, 2) == 18.08
    assert round(res_4pct.supplied_ending) == 135_921
    assert round(res_4pct.reversed_ending) == 420_334
    assert round(res_4pct.ending_gap) == 284_413
    assert res_4pct.supplied_shortfall == 0.0
    assert res_4pct.reversed_shortfall == 0.0

    # Zero-withdrawal commutativity invariant
    res_0pct = simulate_sequence_risk(returns, withdrawal_rate=0.0, initial_wealth=100_000)
    expected_no_wd = 100_000.0 * float(np.prod(1.0 + returns.to_numpy()))
    assert math.isclose(res_0pct.supplied_ending, expected_no_wd, rel_tol=1e-12)
    assert math.isclose(res_0pct.reversed_ending, expected_no_wd, rel_tol=1e-12)
    assert math.isclose(res_0pct.ending_gap, 0.0, abs_tol=1e-9)
    assert round(res_0pct.supplied_ending) == 627_284


def test_sequence_risk_hand_worked_two_step_path():
    """Verify start-of-year withdrawal timing against exact hand calculation."""
    res = simulate_sequence_risk([-0.20, 0.25], withdrawal_rate=0.10, initial_wealth=100)
    np.testing.assert_allclose(res.supplied_path, [100.0, 72.0, 77.5])
    np.testing.assert_allclose(res.reversed_path, [100.0, 112.5, 82.0])

    # Also verify Matplotlib figure lines match identically
    fig = sequence_risk_compare([-0.20, 0.25], withdrawal_rate=0.10, initial_wealth=100)
    assert isinstance(fig, Figure)
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [100.0, 72.0, 77.5])
    np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata(), [100.0, 112.5, 82.0])
    plt.close(fig)


def test_sequence_risk_non_borrowing_depletion_guard():
    """Depleted accounts stay at zero and accumulate exact withdrawal shortfalls."""
    # Start $100, withdraw $60/yr:
    # Supplied [-0.5, 0.2, 0.2]:
    #   Y1: paid 60, rem 40 * 0.5 = 20
    #   Y2: paid 20 (shortfall 40), rem 0 * 1.2 = 0
    #   Y3: paid 0  (shortfall 60), rem 0 * 1.2 = 0 -> total shortfall 100
    res = simulate_sequence_risk([-0.50, 0.20, 0.20], withdrawal_rate=0.60, initial_wealth=100)
    np.testing.assert_allclose(res.supplied_path, [100.0, 20.0, 0.0, 0.0])
    assert math.isclose(res.supplied_shortfall, 100.0, abs_tol=1e-12)
    assert (res.supplied_path >= 0.0).all()
    assert (res.reversed_path >= 0.0).all()


def test_sequence_risk_shared_yaxis_and_input_immutability():
    """Shared y-axis across 4% and 0% demos; caller array is never mutated."""
    returns = load_sp500_reference_returns()
    arr = returns.to_numpy().copy()
    arr_before = arr.copy()

    fig_4 = sequence_risk_compare(arr, withdrawal_rate=0.04)
    fig_0 = sequence_risk_compare(arr, withdrawal_rate=0.0)
    np.testing.assert_array_equal(arr, arr_before)
    np.testing.assert_allclose(fig_4.axes[0].get_ylim(), fig_0.axes[0].get_ylim())
    plt.close(fig_4)
    plt.close(fig_0)


@pytest.mark.parametrize(
    "bad_returns, exc_type",
    [
        ([0.10, np.nan, -0.05], ValueError),
        ([0.10, np.inf], ValueError),
        ([0.10, -np.inf], ValueError),
        ([True, 0.10], TypeError),
        ([False, 0.10], TypeError),
        (pd.Series([0.10, True]), TypeError),
        (np.array([True, False]), TypeError),
        (["0.10", "0.20"], TypeError),
        ([0.10, -1.01], ValueError),
        ([0.10], ValueError),
        ([[0.10, 0.20], [0.05, 0.05]], ValueError),
        ("not-a-vector", TypeError),
    ],
)
def test_sequence_risk_rejects_invalid_returns(bad_returns, exc_type):
    """Strict input defensive guards reject NaN, inf, booleans, <-1, and bad shapes."""
    with pytest.raises(exc_type):
        simulate_sequence_risk(bad_returns)


@pytest.mark.parametrize(
    "kwargs, exc_type",
    [
        ({"withdrawal_rate": True}, TypeError),
        ({"initial_wealth": False}, TypeError),
        ({"withdrawal_rate": -0.01}, ValueError),
        ({"withdrawal_rate": 1.05}, ValueError),
        ({"withdrawal_rate": np.nan}, ValueError),
        ({"initial_wealth": 0.0}, ValueError),
        ({"initial_wealth": -1000.0}, ValueError),
        ({"initial_wealth": np.inf}, ValueError),
    ],
)
def test_sequence_risk_rejects_invalid_scalars(kwargs, exc_type):
    """Scalar guards reject booleans, non-finite values, and out-of-range bounds."""
    with pytest.raises(exc_type):
        simulate_sequence_risk([0.05, -0.02], **kwargs)


def test_sequence_risk_overflow_guard():
    """Overflowing return sequences raise ValueError instead of silent inf."""
    with pytest.raises(ValueError, match="too large"):
        simulate_sequence_risk([1e200, 1e200], withdrawal_rate=0.0, initial_wealth=1e100)


# ---------------------------------------------------------------------------
# Module 2: Brier Calibration Audit & Murphy (1973) Decomposition Tests
# ---------------------------------------------------------------------------


def test_murphy_decomposition_exact_identity_unique_and_binned():
    """Exact algebraic identity BS == REL - RES + UNC + WBT holds to machine precision."""
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=250)
    # Discrete probabilities (unique strategy -> WBT identically zero)
    p_disc = rng.choice([0.05, 0.20, 0.50, 0.85], size=250)
    dec_u = murphy_brier_decomposition(y, p_disc, bin_strategy="unique")
    assert math.isclose(dec_u.within_bin_term, 0.0, abs_tol=1e-15)
    assert math.isclose(
        dec_u.reliability - dec_u.resolution + dec_u.uncertainty,
        dec_u.brier_score,
        abs_tol=1e-14,
    )
    assert math.isclose(dec_u.brier_score, brier_score(y, p_disc), abs_tol=1e-15)

    # Continuous probabilities with quantile and uniform bins
    p_cont = rng.uniform(0.01, 0.99, size=250)
    for strat in ("quantile", "uniform"):
        dec = murphy_brier_decomposition(y, p_cont, n_bins=8, bin_strategy=strat)
        reconstructed = dec.reliability - dec.resolution + dec.uncertainty + dec.within_bin_term
        assert math.isclose(reconstructed, dec.brier_score, abs_tol=1e-14)
        assert dec.reliability >= -1e-15
        assert dec.resolution >= -1e-15
        assert dec.uncertainty >= 0.0


def test_murphy_constant_forecast_has_zero_resolution():
    """A constant probability forecast has zero resolution and BS = (p-ybar)^2 + UNC."""
    y = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 0])
    p = np.full(10, 0.35)
    dec = murphy_brier_decomposition(y, p, bin_strategy="unique")
    assert math.isclose(dec.resolution, 0.0, abs_tol=1e-15)
    assert math.isclose(dec.reliability, (0.35 - 0.20) ** 2, abs_tol=1e-15)
    assert math.isclose(dec.uncertainty, 0.20 * 0.80, abs_tol=1e-15)
    assert math.isclose(dec.brier_score, dec.reliability + dec.uncertainty, abs_tol=1e-15)


def test_roc_auc_exact_known_values_and_ties():
    """Verify exact ROC AUC on perfect, inverted, tied, and single-class inputs."""
    assert math.isclose(roc_auc_score_exact([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
    assert math.isclose(roc_auc_score_exact([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
    assert math.isclose(roc_auc_score_exact([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
    # Single tie between one pos and one neg: 3/4 = 0.75
    assert math.isclose(roc_auc_score_exact([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]), 0.875)
    with pytest.raises(ValueError, match="one class"):
        roc_auc_score_exact([0, 0, 0], [0.1, 0.2, 0.3])


def test_within_window_spearman_detects_monotonic_signal_equivalence():
    """Monotonic transforms within each window yield Spearman rho == 1.000."""
    df = pd.DataFrame(
        {
            "window": ["Q1"] * 5 + ["Q2"] * 5 + ["Q3_const"] * 4,
            "signal": [10.0, 12.0, 15.0, 18.0, 22.0, 11.0, 13.0, 14.0, 19.0, 25.0, 15.0, 15.0, 15.0, 15.0],
            "prob": [0.01, 0.02, 0.05, 0.10, 0.30, 0.005, 0.015, 0.02, 0.08, 0.25, 0.04, 0.04, 0.04, 0.04],
        }
    )
    audit = within_window_spearman_audit(df, "window", "signal", "prob")
    assert audit.windows_evaluated == 2
    assert audit.windows_skipped_constant == 1
    assert math.isclose(audit.min_spearman, 1.0, abs_tol=1e-12)
    assert math.isclose(audit.max_spearman, 1.0, abs_tol=1e-12)


def test_temporal_holdout_seal_blocks_future_leakage():
    """TemporalHoldoutSeal locks future rows and raises on post-seal assertions."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-11-01", "2019-12-31", "2020-01-02", "2020-03-16"]),
            "y_true": [0, 1, 1, 1],
            "episode_id": [np.nan, 1.0, 2.0, 3.0],
        }
    )
    seal = TemporalHoldoutSeal(seal_date="2019-12-31", min_positive_episodes=3)
    unsealed, report = seal.partition_and_seal(df)
    assert len(unsealed) == 2
    assert report.sealed_row_count == 2
    assert len(report.sealed_dates_sha256) == 64
    assert report.positive_episodes_observed == 1
    assert report.meets_evidence_threshold is False

    seal.assert_unsealed(unsealed["date"])
    with pytest.raises(ValueError, match="Temporal holdout seal violation"):
        seal.assert_unsealed(df["date"])


def test_synthetic_volatility_calibration_demo_reproducible_phenomenon():
    """Verify deterministic ~23% Brier reduction via reliability despite ROC AUC < 0.5."""
    rep = run_synthetic_volatility_calibration_demo(seed=42)
    assert rep.brier_reduction_vs_two_state_pct >= 18.0
    assert rep.continuous_logit_metrics.reliability < rep.two_state_metrics.reliability
    assert rep.continuous_logit_metrics.resolution < 0.002
    assert rep.daily_logit_roc_auc < 0.50
    assert rep.spearman_audit.windows_evaluated == 23
    assert math.isclose(rep.spearman_audit.min_spearman, 1.0, abs_tol=1e-12)
    assert rep.holdout_seal.meets_evidence_threshold is False
    assert rep.holdout_seal.sealed_row_count > 0
    # Oracle in-sample constant strictly beats or matches the walk-forward model
    assert rep.oracle_constant_brier <= rep.continuous_logit_metrics.brier_score


# ---------------------------------------------------------------------------
# Module 3: Group-Calibrated Split-Conformal Gating Tests
# ---------------------------------------------------------------------------


def test_min_calibration_size_exact_thresholds():
    """90% finite intervals require n>=9; 95% require n>=19."""
    assert min_calibration_size(0.10) == 9
    assert min_calibration_size(0.05) == 19
    assert min_calibration_size(0.20) == 4
    with pytest.raises(ValueError):
        min_calibration_size(0.0)
    with pytest.raises(ValueError):
        min_calibration_size(1.0)


def test_split_conformal_quantile_boundary_n8_vs_n9():
    """Exact Decimal boundary: n=8 yields inf at alpha=0.10; n=9 yields max(|r|)."""
    res_8 = np.linspace(0.01, 0.08, 8)
    assert math.isinf(split_conformal_quantile(res_8, alpha=0.10))

    res_9 = np.array([-0.09, 0.01, -0.02, 0.03, 0.04, -0.05, 0.06, 0.07, 0.08])
    q_9 = split_conformal_quantile(res_9, alpha=0.10)
    assert math.isclose(q_9, 0.09, abs_tol=1e-15)

    # At n=19, alpha=0.05 -> k = ceil(20 * 0.95) = 19 -> max abs residual
    res_19 = np.arange(1, 20, dtype=float) / 100.0
    assert math.isclose(split_conformal_quantile(res_19, alpha=0.05), 0.19, abs_tol=1e-15)
    assert math.isinf(split_conformal_quantile(res_19[:-1], alpha=0.05))


def test_group_calibrator_refuses_cross_group_borrowing():
    """Unseen or undersized subgroups always return q_hat=inf and flag for measurement."""
    cal = GroupConformalCalibrator(alpha=0.10)
    cal.fit(
        groups=["US_NDT"] * 12 + ["EM_FGD"] * 4,
        y_true=np.zeros(16),
        y_pred=np.full(16, 0.10),
    )
    assert math.isclose(cal.get_quantile("US_NDT"), 0.10, abs_tol=1e-15)
    assert math.isinf(cal.get_quantile("EM_FGD"))
    assert math.isinf(cal.get_quantile("UNSEEN_REGION"))

    ev_em = cal.evaluate_facility("EM_SPARSE", y_pred_current=0.20, y_baseline=0.80)
    assert ev_em.conformal_decision == ComplianceDecision.NEEDS_PHYSICAL_MEASUREMENT
    assert ev_em.point_decision == ComplianceDecision.PASS


def test_three_way_compliance_gate_boundaries():
    """Verify PASS, FAIL, and touching-line -> NEEDS_PHYSICAL_MEASUREMENT."""
    # Baseline CF=0.80, target reduction=40% -> threshold current CF = 0.48
    # Clear PASS: y_pred=0.10, q_hat=0.10 -> upper CF=0.20 -> r_low=0.75 > 0.40
    ev_pass = GroupConformalCalibrator.gate_reduction_decision(
        y_pred_current=0.10, y_baseline=0.80, q_hat=0.10, target_reduction=0.40
    )
    assert ev_pass.conformal_decision == ComplianceDecision.PASS

    # Clear FAIL: y_pred=0.70, q_hat=0.10 -> lower CF=0.60 -> r_high=0.25 < 0.40
    ev_fail = GroupConformalCalibrator.gate_reduction_decision(
        y_pred_current=0.70, y_baseline=0.80, q_hat=0.10, target_reduction=0.40
    )
    assert ev_fail.conformal_decision == ComplianceDecision.FAIL

    # Touching the 40% boundary exactly: y_pred=0.38, q_hat=0.10 -> upper CF=0.48 -> r_low=0.40
    # Touching counts as crossing -> NEEDS_PHYSICAL_MEASUREMENT
    ev_touch = GroupConformalCalibrator.gate_reduction_decision(
        y_pred_current=0.38, y_baseline=0.80, q_hat=0.10, target_reduction=0.40
    )
    assert math.isclose(ev_touch.interval_low, 0.40, abs_tol=1e-12)
    assert ev_touch.conformal_decision == ComplianceDecision.NEEDS_PHYSICAL_MEASUREMENT


def test_binomial_kill_switch_false_alarm_probabilities():
    """Verify binomial false-alarm power decreases monotonically with n_eval."""
    p50 = binomial_kill_switch_false_alarm_prob(50, nominal_coverage=0.90, kill_threshold=0.85)
    p100 = binomial_kill_switch_false_alarm_prob(100, nominal_coverage=0.90, kill_threshold=0.85)
    p200 = binomial_kill_switch_false_alarm_prob(200, nominal_coverage=0.90, kill_threshold=0.85)
    assert 0.11 < p50 < 0.13
    assert 0.035 < p100 < 0.045
    assert 0.005 < p200 < 0.015
    assert p50 > p100 > p200


def test_coverage_kill_switch_monitor_respects_min_eval_power():
    """Kill switch triggers below 85% only when n_eval >= min_eval_n."""
    mon = CoverageKillSwitchMonitor(kill_threshold=0.85, min_eval_n=100)
    # 80% coverage on n=50 -> insufficient power, does not trigger
    y50 = np.zeros(50)
    lo50 = np.concatenate([np.full(40, -1.0), np.full(10, 0.5)])
    hi50 = np.full(50, 1.0)
    st_small = mon.evaluate_group("SMALL", y50, lo50, hi50)
    assert math.isclose(st_small.empirical_coverage, 0.80)
    assert st_small.sufficient_eval_power is False
    assert st_small.kill_switch_triggered is False

    # 80% coverage on n=100 -> sufficient power, triggers kill switch
    y100 = np.zeros(100)
    lo100 = np.concatenate([np.full(80, -1.0), np.full(20, 0.5)])
    hi100 = np.full(100, 1.0)
    st_big = mon.evaluate_group("BIG", y100, lo100, hi100)
    assert math.isclose(st_big.empirical_coverage, 0.80)
    assert st_big.sufficient_eval_power is True
    assert st_big.kill_switch_triggered is True


def test_conformal_gating_monte_carlo_suite_seed_101():
    """Verify deterministic Monte Carlo outcomes across all 5 scenarios (seed=101)."""
    suite = run_conformal_gating_simulation(seed=101)
    by_id = {s.scenario_id: s for s in suite.scenarios}

    # S1: In-distribution achieves >=85% coverage and cuts false-pass sharply
    s1 = by_id["S1_in_distribution_ndt"]
    assert s1.empirical_coverage >= 0.85
    assert s1.kill_switch_triggered is False
    assert s1.conformal_false_pass_rate < s1.point_false_pass_rate * 0.20

    # S2: Biased external own-group calibration absorbs bias into width
    s2 = by_id["S2_biased_external_fgd"]
    assert s2.empirical_coverage >= 0.85
    assert s2.kill_switch_triggered is False
    assert s2.point_false_pass_rate > 0.30
    assert s2.conformal_false_pass_rate < 0.05

    # S3: Distribution shift drops coverage < 85% and triggers kill switch
    s3 = by_id["S3_distribution_shift"]
    assert s3.empirical_coverage < 0.85
    assert s3.kill_switch_triggered is True

    # S4: Sparse subgroup refuses borrowing -> 100% flagged, 0% false pass
    s4 = by_id["S4_unrepresented_subgroup"]
    assert math.isinf(s4.q_hat)
    assert math.isclose(s4.conformal_flag_rate, 1.0)
    assert math.isclose(s4.conformal_false_pass_rate, 0.0)

    # S5: Anti-pattern cross-region borrowing collapses coverage & spikes false pass
    s5 = by_id["S5_antipattern_cross_region_borrowing"]
    assert s5.empirical_coverage < 0.80
    assert s5.kill_switch_triggered is True
    assert s5.conformal_false_pass_rate > s2.conformal_false_pass_rate * 2.0


def test_cli_strict_rfc8259_json_serialization():
    """Verify CLI --json output conforms strictly to RFC 8259 (no bare Infinity/NaN)."""
    import importlib.util
    import json
    from pathlib import Path

    cli_path = Path(__file__).resolve().parents[1] / "examples" / "run_all_diagnostics.py"
    spec = importlib.util.spec_from_file_location("run_all_diagnostics", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    summary = mod.collect_all_diagnostics()
    payload = json.dumps(mod.sanitize_for_strict_json(summary), allow_nan=False)

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 constant emitted: {token}")

    parsed = json.loads(payload, parse_constant=_reject_constant)
    s4 = parsed["module_3_conformal_gating"]["scenarios"][3]
    assert s4["scenario_id"] == "S4_unrepresented_subgroup"
    assert s4["q_hat"] == "inf"
