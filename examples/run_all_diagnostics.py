"""Deterministic CLI runner regenerating all quantitative diagnostics.

Usage:
    PYTHONPATH=src python3 examples/run_all_diagnostics.py
    PYTHONPATH=src python3 examples/run_all_diagnostics.py --json
    PYTHONPATH=src python3 examples/run_all_diagnostics.py --save-plot /tmp/sequence_risk.png
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow direct execution without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risk_validation import (
    load_sp500_reference_returns,
    min_calibration_size,
    run_conformal_gating_simulation,
    run_synthetic_volatility_calibration_demo,
    sequence_risk_compare,
    simulate_sequence_risk,
)


def collect_all_diagnostics(save_plot: str | None = None) -> dict:
    """Execute all three diagnostic modules and return structured outputs."""
    returns = load_sp500_reference_returns()
    seq_4pct = simulate_sequence_risk(returns, withdrawal_rate=0.04, initial_wealth=100_000.0)
    seq_0pct = simulate_sequence_risk(returns, withdrawal_rate=0.0, initial_wealth=100_000.0)
    seq_toy = simulate_sequence_risk([-0.20, 0.25], withdrawal_rate=0.10, initial_wealth=100.0)

    if save_plot:
        out_path = Path(save_plot)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig = sequence_risk_compare(returns, withdrawal_rate=0.04, initial_wealth=100_000.0)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    vol_report = run_synthetic_volatility_calibration_demo(seed=42)
    conf_suite = run_conformal_gating_simulation(seed=101)

    return {
        "module_1_sequence_risk": {
            "sample_years": f"{int(returns.index.min())}-{int(returns.index.max())}",
            "n_years": seq_4pct.n_years,
            "mean_return_pct": round(seq_4pct.mean_return * 100.0, 2),
            "sample_std_pct": round(seq_4pct.sample_std * 100.0, 2),
            "withdrawal_4pct": {
                "supplied_ending_usd": round(seq_4pct.supplied_ending, 2),
                "reversed_ending_usd": round(seq_4pct.reversed_ending, 2),
                "ending_gap_usd": round(seq_4pct.ending_gap, 2),
                "supplied_shortfall_usd": round(seq_4pct.supplied_shortfall, 2),
                "reversed_shortfall_usd": round(seq_4pct.reversed_shortfall, 2),
            },
            "withdrawal_0pct": {
                "supplied_ending_usd": round(seq_0pct.supplied_ending, 2),
                "reversed_ending_usd": round(seq_0pct.reversed_ending, 2),
                "ending_gap_usd": round(seq_0pct.ending_gap, 6),
            },
            "hand_worked_two_step_check": {
                "supplied_path": [round(float(x), 4) for x in seq_toy.supplied_path],
                "reversed_path": [round(float(x), 4) for x in seq_toy.reversed_path],
            },
        },
        "module_2_brier_calibration_audit": {
            "seed": vol_report.seed,
            "n_anchors": vol_report.n_anchors,
            "n_positive_anchors": vol_report.n_positive_anchors,
            "n_daily_eval": vol_report.n_daily_eval,
            "n_daily_positives": vol_report.n_daily_positives,
            "threshold_false_alarm_anchors": vol_report.threshold_false_alarm_anchors,
            "threshold_hits_anchors": vol_report.threshold_hits_anchors,
            "oracle_constant_brier": round(vol_report.oracle_constant_brier, 6),
            "brier_reduction_vs_two_state_pct": round(
                vol_report.brier_reduction_vs_two_state_pct, 2
            ),
            "brier_reduction_vs_constant_pct": round(
                vol_report.brier_reduction_vs_constant_pct, 2
            ),
            "daily_logit_roc_auc": round(vol_report.daily_logit_roc_auc, 4),
            "daily_signal_roc_auc": round(vol_report.daily_signal_roc_auc, 4),
            "models": {
                "constant": asdict(vol_report.constant_metrics),
                "two_state": asdict(vol_report.two_state_metrics),
                "continuous_logit": asdict(vol_report.continuous_logit_metrics),
            },
            "within_window_spearman": {
                "windows_evaluated": vol_report.spearman_audit.windows_evaluated,
                "windows_skipped_constant": vol_report.spearman_audit.windows_skipped_constant,
                "min_spearman": round(vol_report.spearman_audit.min_spearman, 6),
                "max_spearman": round(vol_report.spearman_audit.max_spearman, 6),
                "median_spearman": round(vol_report.spearman_audit.median_spearman, 6),
            },
            "holdout_seal": asdict(vol_report.holdout_seal),
        },
        "module_3_conformal_gating": {
            "seed": conf_suite.seed,
            "alpha": conf_suite.alpha,
            "min_calibration_n_90pct": min_calibration_size(0.10),
            "min_calibration_n_95pct": min_calibration_size(0.05),
            "target_reduction": conf_suite.target_reduction,
            "kill_threshold": conf_suite.kill_threshold,
            "kill_switch_false_alarm_by_n": {
                str(k): round(v * 100.0, 2)
                for k, v in conf_suite.kill_switch_false_alarm_by_n.items()
            },
            "scenarios": [asdict(s) for s in conf_suite.scenarios],
            "calibration_size_sweep": [asdict(p) for p in conf_suite.calibration_size_sweep],
        },
    }


def print_human_report(summary: dict) -> None:
    """Print a compact, readable diagnostic summary to stdout."""
    m1 = summary["module_1_sequence_risk"]
    print("=" * 78)
    print("MODULE 1: SEQUENCE-OF-RETURNS RISK (S&P 500 Public Reference, 2000-2024)")
    print("=" * 78)
    print(
        f"Sample: {m1['sample_years']} ({m1['n_years']} yrs) | "
        f"Arithmetic Mean: {m1['mean_return_pct']:.2f}% | "
        f"Sample SD: {m1['sample_std_pct']:.2f}%"
    )
    w4 = m1["withdrawal_4pct"]
    print(
        f"4% Withdrawal ($4,000/yr): Supplied=${w4['supplied_ending_usd']:,.0f} | "
        f"Reversed=${w4['reversed_ending_usd']:,.0f} | "
        f"Gap=${w4['ending_gap_usd']:,.0f} | "
        f"Shortfalls=${w4['supplied_shortfall_usd']:,.0f}/${w4['reversed_shortfall_usd']:,.0f}"
    )
    w0 = m1["withdrawal_0pct"]
    print(
        f"0% Withdrawal (Control):   Supplied=${w0['supplied_ending_usd']:,.0f} | "
        f"Reversed=${w0['reversed_ending_usd']:,.0f} | "
        f"Gap=${w0['ending_gap_usd']:,.0f}"
    )
    toy = m1["hand_worked_two_step_check"]
    print(
        f"2-Step Invariant Check:    Supplied={toy['supplied_path']} | "
        f"Reversed={toy['reversed_path']}"
    )

    m2 = summary["module_2_brier_calibration_audit"]
    print("\n" + "=" * 78)
    print("MODULE 2: BRIER CALIBRATION AUDIT & MURPHY (1973) DECOMPOSITION (SYNTHETIC PATH)")
    print("=" * 78)
    print(
        f"Seed: {m2['seed']} | Anchors: {m2['n_anchors']} "
        f"(Positives: {m2['n_positive_anchors']}) | "
        f"Daily Eval: {m2['n_daily_eval']} (Positives: {m2['n_daily_positives']})"
    )
    print(
        f"Brier Reduction (ContinuousLogit vs TwoState): "
        f"{m2['brier_reduction_vs_two_state_pct']:.2f}% | "
        f"vs Constant: {m2['brier_reduction_vs_constant_pct']:.2f}% | "
        f"Oracle Constant Brier: {m2['oracle_constant_brier']:.5f}"
    )
    for key in ("constant", "two_state", "continuous_logit"):
        md = m2["models"][key]
        print(
            f"  {md['name']:<24} Brier={md['brier_score']:.5f} | "
            f"REL={md['reliability']:.5f} | RES={md['resolution']:.5f} | "
            f"UNC={md['uncertainty']:.5f} | WBT={md['within_bin_term']:+.5f} | "
            f"MeanP={md['mean_predicted_prob']*100:.2f}% | "
            f"PosSqErrShare={md['positive_day_squared_error_share']*100:.1f}%"
        )
    oracle_p = m2["n_positive_anchors"] / m2["n_anchors"]
    oracle_pos_share = (1.0 - oracle_p) * 100.0
    print(
        f"  {'OracleConstant(in-samp)':<24} Brier={m2['oracle_constant_brier']:.5f} | "
        f"REL=0.00000 | RES=0.00000 | UNC={m2['oracle_constant_brier']:.5f} | "
        f"WBT=+0.00000 | MeanP={oracle_p*100:.2f}% | PosSqErrShare={oracle_pos_share:.1f}%"
    )
    sp = m2["within_window_spearman"]
    hs = m2["holdout_seal"]
    print(
        f"Daily ROC AUC: Logit={m2['daily_logit_roc_auc']:.3f} | "
        f"RawSignal={m2['daily_signal_roc_auc']:.3f} | "
        f"Hard Threshold(>20) Anchors: {m2['threshold_false_alarm_anchors']} false alarms, "
        f"{m2['threshold_hits_anchors']} hits"
    )
    print(
        f"Within-Quarter Spearman (Logit vs Signal): "
        f"{sp['windows_evaluated']} quarters | min={sp['min_spearman']:.3f}, "
        f"max={sp['max_spearman']:.3f}"
    )
    print(
        f"Temporal Holdout Seal: seal_date={hs['seal_date']} | "
        f"sealed_rows={hs['sealed_row_count']} | "
        f"sha256={hs['sealed_dates_sha256'][:12]}... | "
        f"evidence_ok={hs['meets_evidence_threshold']} "
        f"({hs['positive_episodes_observed']}/{hs['min_positive_episodes']} episodes)"
    )

    m3 = summary["module_3_conformal_gating"]
    print("\n" + "=" * 78)
    print("MODULE 3: GROUP-CALIBRATED SPLIT-CONFORMAL COMPLIANCE GATING")
    print("=" * 78)
    print(
        f"Seed: {m3['seed']} | Nominal Coverage: {(1-m3['alpha'])*100:.0f}% "
        f"(min n={m3['min_calibration_n_90pct']}; 95% min n={m3['min_calibration_n_95pct']}) | "
        f"Target Reduction: {m3['target_reduction']*100:.0f}% | "
        f"Kill-Switch Floor: <{m3['kill_threshold']*100:.0f}%"
    )
    fa = m3["kill_switch_false_alarm_by_n"]
    print(
        f"Binomial Kill-Switch False-Alarm Prob (at true 90% coverage): "
        f"n=50 -> {fa['50']:.2f}% | n=100 -> {fa['100']:.2f}% | n=200 -> {fa['200']:.2f}%"
    )
    for sc in m3["scenarios"]:
        q_val = sc["q_hat"]
        q_str = "inf" if (isinstance(q_val, str) or not math.isfinite(q_val)) else f"{q_val:.3f}"
        ks_str = "HALT" if sc["kill_switch_triggered"] else "OK"
        print(
            f"  {sc['scenario_id']:<38} q={q_str:<5} | Cov={sc['empirical_coverage']*100:5.1f}% ({ks_str:<4}) | "
            f"PtFP={sc['point_false_pass_rate']*100:5.1f}% -> ConfFP={sc['conformal_false_pass_rate']*100:4.1f}% | "
            f"Flag={sc['conformal_flag_rate']*100:5.1f}%"
        )
    print("Calibration Size Sweep (S1 In-Distribution NDT, 50-draw MC average):")
    for pt in m3["calibration_size_sweep"]:
        print(
            f"  n_cal={pt['n_cal']:>3} | mean_q={pt['mean_q_hat']:.3f} | "
            f"Cov={pt['mean_empirical_coverage']*100:5.1f}% (SD={pt['std_empirical_coverage']*100:4.1f}%) | "
            f"Flag={pt['mean_conformal_flag_rate']*100:5.1f}% | "
            f"ConfFP={pt['mean_conformal_false_pass_rate']*100:4.2f}%"
        )


def sanitize_for_strict_json(obj):
    """Convert non-finite floats to RFC 8259 compliant JSON values."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_strict_json(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all quantitative risk validation diagnostics."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output strict RFC 8259 machine-readable JSON instead of text summary.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional path to save the sequence-of-returns comparison PNG.",
    )
    args = parser.parse_args()
    summary = collect_all_diagnostics(save_plot=args.save_plot)
    if args.json:
        print(json.dumps(sanitize_for_strict_json(summary), indent=2, allow_nan=False))
    else:
        print_human_report(summary)


if __name__ == "__main__":
    main()
