"""Group-calibrated split-conformal prediction intervals and compliance gating.

Wraps frozen point-estimate ML pipelines (e.g., satellite-based industrial
utilisation / emissions trackers) with distribution-free, finite-sample
prediction intervals calibrated separately per subgroup:

    q_hat_g = ceil((n_g + 1) * (1 - alpha))-th smallest |y_hat - y| in group g

Key governance controls:
1. Exact minimum calibration size guard: finite (1 - alpha) intervals require
   n_g >= ceil((1 - alpha) / alpha) — i.e., n_g >= 9 for 90% coverage and
   n_g >= 19 for 95% coverage. Smaller groups receive q_hat = inf.
2. Strict refusal of cross-group quantile borrowing: subgroups without
   sufficient held-out ground truth are flagged ``NEEDS_PHYSICAL_MEASUREMENT``
   rather than silently borrowing another region's calibration quantile.
3. Three-way compliance gate (Rule A):
   - ``PASS``: entire conformal reduction interval strictly above target line.
   - ``FAIL``: entire conformal reduction interval strictly below target line.
   - ``NEEDS_PHYSICAL_MEASUREMENT``: interval crosses or touches target line,
     or subgroup lacks a finite conformal quantile.
4. Coverage kill-switch monitor: flags deployment halt if any monitored
   subgroup's empirical coverage falls below 85% (with exact binomial
   false-alarm power calculation to set minimum evaluation sample sizes).

References:
    - Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to
      conformal prediction and distribution-free uncertainty quantification.
      arXiv:2107.07511.
    - Couture, H. D., et al. (2024). Estimating carbon dioxide emissions from
      power plant water vapor plumes using satellite imagery and machine
      learning. Remote Sensing, 16(7), 1290.
    - Gurney, K. R., et al. (2024). Environmental Research Letters, 19(11),
      114062. https://doi.org/10.1088/1748-9326/ad8364

Redaction note:
    Implements textbook group-balanced split-conformal quantiles and synthetic
    gating stress tests. Proprietary production data-ingestion connectors,
    live risk-queue routing thresholds, and automated literature-audit agent
    pipelines are withheld from this showcase.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
import math
from typing import Sequence

import numpy as np
from scipy.stats import binom


class ComplianceDecision(str, Enum):
    """Three-way compliance decision emitted by conformal gating."""

    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_PHYSICAL_MEASUREMENT = "NEEDS_PHYSICAL_MEASUREMENT"


def min_calibration_size(alpha: float = 0.10) -> int:
    """Minimum held-out calibration count required for a finite conformal interval.

    Finite-sample split conformal requires ``ceil((n + 1) * (1 - alpha)) <= n``,
    which holds if and only if ``n >= ceil((1 - alpha) / alpha)``.
    For ``alpha = 0.10`` (90% coverage), returns ``9``.
    For ``alpha = 0.05`` (95% coverage), returns ``19``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly inside (0, 1).")
    alpha_dec = Decimal(str(alpha))
    one_minus_alpha = Decimal("1") - alpha_dec
    ratio = one_minus_alpha / alpha_dec
    return int(math.ceil(ratio))


def split_conformal_quantile(
    residuals: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute the exact finite-sample split-conformal quantile ``q_hat``.

    Uses exact ``Decimal`` arithmetic for ``k = ceil((n + 1) * (1 - alpha))``
    to eliminate IEEE-754 floating-point boundary bugs (e.g. ``10 * 0.9``).
    Returns ``math.inf`` when ``k > n`` (including ``n < 9`` at ``alpha=0.10``).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly inside (0, 1).")

    arr = np.asarray(residuals, dtype=float)
    if arr.ndim != 1:
        raise ValueError("residuals must be a 1D vector.")
    if arr.size == 0:
        return math.inf
    if not np.isfinite(arr).all():
        raise ValueError("residuals cannot contain NaN or infinite values.")

    abs_res = np.sort(np.abs(arr))
    n = abs_res.size
    alpha_dec = Decimal(str(alpha))
    k = int(math.ceil(Decimal(n + 1) * (Decimal("1") - alpha_dec)))
    if k > n:
        return math.inf
    return float(abs_res[k - 1])


@dataclass(frozen=True)
class GroupCalibrationState:
    """Stored calibration summary for one subgroup."""

    group_id: str
    n_cal: int
    min_required_n: int
    q_hat: float
    is_finite: bool


@dataclass(frozen=True)
class GateEvaluation:
    """Single-facility conformal interval and compliance decision."""

    group_id: str
    point_reduction: float
    interval_low: float
    interval_high: float
    q_hat_used: float
    point_decision: ComplianceDecision
    conformal_decision: ComplianceDecision


class GroupConformalCalibrator:
    """Subgroup-isolated split-conformal calibrator with three-way compliance gate.

    Calibrates absolute prediction residuals ``|y_hat - y|`` strictly within
    each subgroup. Never borrows quantiles across subgroups when a queried
    group is unseen or has fewer than ``min_calibration_size(alpha)`` samples.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie strictly inside (0, 1).")
        self.alpha = float(alpha)
        self.min_n = min_calibration_size(self.alpha)
        self._groups: dict[str, GroupCalibrationState] = {}

    def fit(
        self,
        groups: Sequence[str],
        y_true: Sequence[float] | np.ndarray,
        y_pred: Sequence[float] | np.ndarray,
    ) -> GroupConformalCalibrator:
        """Fit per-subgroup conformal quantiles on held-out calibration data."""
        g_arr = np.asarray(groups, dtype=object)
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        if g_arr.ndim != 1 or yt.ndim != 1 or yp.ndim != 1:
            raise ValueError("groups, y_true, and y_pred must be 1D.")
        if not (g_arr.size == yt.size == yp.size):
            raise ValueError("groups, y_true, and y_pred must have equal length.")
        if not np.isfinite(yt).all() or not np.isfinite(yp).all():
            raise ValueError("y_true and y_pred must be finite.")

        self._groups.clear()
        for gid in sorted({str(g) for g in g_arr}):
            mask = np.array([str(g) == gid for g in g_arr], dtype=bool)
            res = yp[mask] - yt[mask]
            q_hat = split_conformal_quantile(res, alpha=self.alpha)
            self._groups[gid] = GroupCalibrationState(
                group_id=gid,
                n_cal=int(res.size),
                min_required_n=self.min_n,
                q_hat=q_hat,
                is_finite=math.isfinite(q_hat),
            )
        return self

    def get_group_state(self, group_id: str) -> GroupCalibrationState:
        """Return calibration state for ``group_id`` without cross-group borrowing."""
        gid = str(group_id)
        if gid in self._groups:
            return self._groups[gid]
        return GroupCalibrationState(
            group_id=gid,
            n_cal=0,
            min_required_n=self.min_n,
            q_hat=math.inf,
            is_finite=False,
        )

    def get_quantile(self, group_id: str) -> float:
        """Return ``q_hat`` for ``group_id`` (``math.inf`` if unseen or ``n < min_n``)."""
        return self.get_group_state(group_id).q_hat

    def predict_interval(self, group_id: str, y_pred: float) -> tuple[float, float]:
        """Return ``(y_pred - q_hat, y_pred + q_hat)`` for a single prediction."""
        if not math.isfinite(float(y_pred)):
            raise ValueError("y_pred must be finite.")
        q_hat = self.get_quantile(group_id)
        if not math.isfinite(q_hat):
            return (-math.inf, math.inf)
        return (float(y_pred) - q_hat, float(y_pred) + q_hat)

    @staticmethod
    def gate_reduction_decision(
        y_pred_current: float,
        y_baseline: float,
        q_hat: float,
        target_reduction: float = 0.40,
        group_id: str = "unknown",
    ) -> GateEvaluation:
        """Apply Rule A three-way compliance gating to an emission-reduction target.

        When the facility uses the same fuel in the baseline and current
        periods, the constant emissions factor cancels in the reduction ratio:

            r = 1 - y_current / y_baseline

        With conformal capacity-factor interval ``[y_hat - q_hat, y_hat + q_hat]``
        clipped to physical bounds ``[0, 1]`` for capacity factor, the induced
        reduction interval is:

            r_low  = 1 - min(1.0, y_hat + q_hat) / y_baseline
            r_high = 1 - max(0.0, y_hat - q_hat) / y_baseline

        Decision logic:
        - Point baseline: ``PASS`` if ``r_hat >= target_reduction`` else ``FAIL``.
        - Conformal gate:
          - If ``q_hat`` is infinite -> ``NEEDS_PHYSICAL_MEASUREMENT``.
          - If ``r_low > target_reduction`` -> ``PASS``.
          - If ``r_high < target_reduction`` -> ``FAIL``.
          - Otherwise (interval crosses or touches target) ->
            ``NEEDS_PHYSICAL_MEASUREMENT``.
        """
        if y_baseline <= 0.0 or not math.isfinite(y_baseline):
            raise ValueError("y_baseline must be finite and strictly positive.")
        if not math.isfinite(y_pred_current):
            raise ValueError("y_pred_current must be finite.")
        if not (0.0 < target_reduction < 1.0):
            raise ValueError("target_reduction must lie in (0, 1).")

        r_hat = 1.0 - (float(y_pred_current) / float(y_baseline))
        point_dec = (
            ComplianceDecision.PASS
            if r_hat >= target_reduction
            else ComplianceDecision.FAIL
        )

        if not math.isfinite(q_hat):
            return GateEvaluation(
                group_id=group_id,
                point_reduction=r_hat,
                interval_low=-math.inf,
                interval_high=math.inf,
                q_hat_used=math.inf,
                point_decision=point_dec,
                conformal_decision=ComplianceDecision.NEEDS_PHYSICAL_MEASUREMENT,
            )

        y_upper = min(1.0, float(y_pred_current) + float(q_hat))
        y_lower = max(0.0, float(y_pred_current) - float(q_hat))
        r_low = 1.0 - (y_upper / float(y_baseline))
        r_high = 1.0 - (y_lower / float(y_baseline))

        if r_low > target_reduction:
            conf_dec = ComplianceDecision.PASS
        elif r_high < target_reduction:
            conf_dec = ComplianceDecision.FAIL
        else:
            conf_dec = ComplianceDecision.NEEDS_PHYSICAL_MEASUREMENT

        return GateEvaluation(
            group_id=group_id,
            point_reduction=r_hat,
            interval_low=r_low,
            interval_high=r_high,
            q_hat_used=float(q_hat),
            point_decision=point_dec,
            conformal_decision=conf_dec,
        )

    def evaluate_facility(
        self,
        group_id: str,
        y_pred_current: float,
        y_baseline: float,
        target_reduction: float = 0.40,
    ) -> GateEvaluation:
        """Evaluate a facility using strictly its own subgroup's quantile."""
        q_hat = self.get_quantile(group_id)
        return self.gate_reduction_decision(
            y_pred_current=y_pred_current,
            y_baseline=y_baseline,
            q_hat=q_hat,
            target_reduction=target_reduction,
            group_id=str(group_id),
        )

    def evaluate_facility_borrowed_antipattern(
        self,
        source_group_id: str,
        target_group_id: str,
        y_pred_current: float,
        y_baseline: float,
        target_reduction: float = 0.40,
    ) -> GateEvaluation:
        """Explicit anti-pattern helper: borrow ``source_group_id`` quantile.

        Exists solely for stress-testing and illustrating why cross-region
        quantile borrowing causes empirical coverage collapse and greenwashing
        false passes. Never use in production compliance workflows.
        """
        q_hat = self.get_quantile(source_group_id)
        return self.gate_reduction_decision(
            y_pred_current=y_pred_current,
            y_baseline=y_baseline,
            q_hat=q_hat,
            target_reduction=target_reduction,
            group_id=f"{target_group_id}<-borrowed({source_group_id})",
        )


def binomial_kill_switch_false_alarm_prob(
    n_eval: int,
    nominal_coverage: float = 0.90,
    kill_threshold: float = 0.85,
) -> float:
    """Exact probability that empirical coverage falls strictly below
    ``kill_threshold`` by sampling noise alone under independent draws at
    ``nominal_coverage``.

    Example for ``nominal_coverage = 0.90``, ``kill_threshold = 0.85``:
    - ``n_eval = 50``  -> ~12.2% false-alarm rate (too noisy)
    - ``n_eval = 100`` -> ~4.0% false-alarm rate
    - ``n_eval = 200`` -> ~0.9% false-alarm rate
    """
    if n_eval < 1:
        raise ValueError("n_eval must be >= 1.")
    if not (0.0 < kill_threshold < nominal_coverage < 1.0):
        raise ValueError("Require 0 < kill_threshold < nominal_coverage < 1.")
    # Strictly below kill_threshold: k / n_eval < kill_threshold
    k_max = math.ceil(n_eval * kill_threshold) - 1
    if k_max < 0:
        return 0.0
    return float(binom.cdf(k_max, n_eval, nominal_coverage))


@dataclass(frozen=True)
class KillSwitchGroupStatus:
    """Empirical coverage monitor output for a single subgroup."""

    group_id: str
    n_eval: int
    empirical_coverage: float
    mean_interval_width: float
    sufficient_eval_power: bool
    kill_switch_triggered: bool


class CoverageKillSwitchMonitor:
    """Monitors per-subgroup empirical coverage against an 85% kill-switch floor."""

    def __init__(
        self,
        kill_threshold: float = 0.85,
        min_eval_n: int = 100,
    ) -> None:
        if not (0.0 < kill_threshold < 1.0):
            raise ValueError("kill_threshold must lie in (0, 1).")
        if min_eval_n < 1:
            raise ValueError("min_eval_n must be >= 1.")
        self.kill_threshold = float(kill_threshold)
        self.min_eval_n = int(min_eval_n)

    def evaluate_group(
        self,
        group_id: str,
        y_true: Sequence[float] | np.ndarray,
        y_low: Sequence[float] | np.ndarray,
        y_high: Sequence[float] | np.ndarray,
    ) -> KillSwitchGroupStatus:
        """Compute empirical coverage and check whether the kill switch fires."""
        yt = np.asarray(y_true, dtype=float)
        lo = np.asarray(y_low, dtype=float)
        hi = np.asarray(y_high, dtype=float)
        if not (yt.ndim == lo.ndim == hi.ndim == 1):
            raise ValueError("y_true, y_low, and y_high must be 1D.")
        if not (yt.size == lo.size == hi.size) or yt.size == 0:
            raise ValueError("y_true, y_low, and y_high must have equal non-zero length.")

        covered = (yt >= lo) & (yt <= hi)
        emp_cov = float(np.mean(covered))
        widths = hi - lo
        mean_width = float(np.mean(widths)) if np.isfinite(widths).all() else math.inf
        sufficient = yt.size >= self.min_eval_n
        triggered = sufficient and (emp_cov < self.kill_threshold)

        return KillSwitchGroupStatus(
            group_id=str(group_id),
            n_eval=int(yt.size),
            empirical_coverage=emp_cov,
            mean_interval_width=mean_width,
            sufficient_eval_power=sufficient,
            kill_switch_triggered=triggered,
        )


@dataclass(frozen=True)
class ScenarioMetrics:
    """Summary metrics for one scenario in the Monte Carlo compliance suite."""

    scenario_id: str
    description: str
    n_cal: int
    n_test: int
    q_hat: float
    empirical_coverage: float
    kill_switch_triggered: bool
    point_false_pass_rate: float
    conformal_false_pass_rate: float
    conformal_false_fail_rate: float
    conformal_flag_rate: float
    conformal_direct_pass_rate: float
    conformal_direct_fail_rate: float


@dataclass(frozen=True)
class CalibrationSizeSweepPoint:
    """Monte Carlo average stability of q_hat, coverage, and flag rate vs. n_cal."""

    n_cal: int
    n_trials: int
    mean_q_hat: float
    mean_empirical_coverage: float
    std_empirical_coverage: float
    mean_conformal_flag_rate: float
    mean_conformal_false_pass_rate: float


@dataclass(frozen=True)
class ConformalSimulationSuite:
    """Complete reproducible Monte Carlo output (default seed=101)."""

    seed: int
    alpha: float
    target_reduction: float
    kill_threshold: float
    scenarios: list[ScenarioMetrics]
    calibration_size_sweep: list[CalibrationSizeSweepPoint]
    kill_switch_false_alarm_by_n: dict[int, float]


def _sample_facility_batch(
    rng: np.random.Generator,
    n: int,
    rmse: float,
    bias: float = 0.0,
    target_reduction: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic facility baseline CF, true current CF, and noisy ML prediction.

    Half of facilities are intentionally placed within +/-10 percentage points
    of the 40% reduction boundary to stress-test compliance decisions where
    borderline issuers actually sit.

    ``rmse`` is the target total RMSE; residual standard deviation is derived
    as ``sqrt(max(rmse^2 - bias^2, 1e-6))`` so ``E[(y_hat - y)^2] ~= rmse^2``.
    """
    y_base = rng.uniform(0.55, 0.85, size=n)
    near_boundary = rng.random(n) < 0.50
    true_red = np.where(
        near_boundary,
        rng.uniform(target_reduction - 0.10, target_reduction + 0.10, size=n),
        rng.uniform(0.05, 0.75, size=n),
    )
    y_true = np.clip(y_base * (1.0 - true_red), 0.02, 0.98)
    sigma = math.sqrt(max(rmse**2 - bias**2, 1e-6))
    y_pred = np.clip(y_true + bias + rng.normal(0.0, sigma, size=n), 0.0, 1.0)
    return y_base, y_true, y_pred


def _evaluate_scenario(
    scenario_id: str,
    description: str,
    n_cal: int,
    q_hat: float,
    y_base: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_reduction: float,
    monitor: CoverageKillSwitchMonitor,
) -> ScenarioMetrics:
    n_test = int(y_true.size)
    true_red = 1.0 - (y_true / y_base)
    true_pass = true_red >= target_reduction

    if math.isfinite(q_hat):
        y_lo = np.clip(y_pred - q_hat, 0.0, 1.0)
        y_hi = np.clip(y_pred + q_hat, 0.0, 1.0)
    else:
        y_lo = np.full(n_test, -math.inf)
        y_hi = np.full(n_test, math.inf)

    ks_status = monitor.evaluate_group(scenario_id, y_true, y_lo, y_hi)

    point_false_pass = 0
    conf_false_pass = 0
    conf_false_fail = 0
    conf_flag = 0
    conf_pass = 0
    conf_fail = 0

    for i in range(n_test):
        ev = GroupConformalCalibrator.gate_reduction_decision(
            y_pred_current=float(y_pred[i]),
            y_baseline=float(y_base[i]),
            q_hat=q_hat,
            target_reduction=target_reduction,
            group_id=scenario_id,
        )
        if ev.point_decision == ComplianceDecision.PASS and not true_pass[i]:
            point_false_pass += 1
        if ev.conformal_decision == ComplianceDecision.PASS:
            conf_pass += 1
            if not true_pass[i]:
                conf_false_pass += 1
        elif ev.conformal_decision == ComplianceDecision.FAIL:
            conf_fail += 1
            if true_pass[i]:
                conf_false_fail += 1
        else:
            conf_flag += 1

    return ScenarioMetrics(
        scenario_id=scenario_id,
        description=description,
        n_cal=n_cal,
        n_test=n_test,
        q_hat=float(q_hat),
        empirical_coverage=ks_status.empirical_coverage,
        kill_switch_triggered=ks_status.kill_switch_triggered,
        point_false_pass_rate=point_false_pass / n_test,
        conformal_false_pass_rate=conf_false_pass / n_test,
        conformal_false_fail_rate=conf_false_fail / n_test,
        conformal_flag_rate=conf_flag / n_test,
        conformal_direct_pass_rate=conf_pass / n_test,
        conformal_direct_fail_rate=conf_fail / n_test,
    )


def run_conformal_gating_simulation(
    seed: int = 101,
    alpha: float = 0.10,
    target_reduction: float = 0.40,
    kill_threshold: float = 0.85,
    n_test: int = 2000,
) -> ConformalSimulationSuite:
    """Run the deterministic Monte Carlo compliance-gating simulation suite.

    Parameters are grounded in published capacity-factor validation errors
    (Couture et al., 2024, Table 5: NDT external RMSE 0.199; FGD external RMSE
    0.323 and MBE -0.252) on an illustrative 40% facility reduction threshold.
    """
    rng = np.random.default_rng(seed)
    monitor = CoverageKillSwitchMonitor(
        kill_threshold=kill_threshold, min_eval_n=100
    )
    calibrator = GroupConformalCalibrator(alpha=alpha)

    # Generate held-out calibration sets per subgroup (n_cal=200 for well-sampled
    # groups, n_cal=4 for the sparse emerging-market subgroup < 9 required)
    n_cal_main = 200
    _, y_ndt_cal, p_ndt_cal = _sample_facility_batch(
        rng, n=n_cal_main, rmse=0.199, bias=0.0, target_reduction=target_reduction
    )
    _, y_fgd_cal, p_fgd_cal = _sample_facility_batch(
        rng, n=n_cal_main, rmse=0.323, bias=-0.252, target_reduction=target_reduction
    )
    _, y_em_cal, p_em_cal = _sample_facility_batch(
        rng, n=4, rmse=0.323, bias=-0.252, target_reduction=target_reduction
    )

    calibrator.fit(
        groups=(["NDT_ID"] * n_cal_main)
        + (["FGD_EXT"] * n_cal_main)
        + (["EM_SPARSE"] * 4),
        y_true=np.concatenate([y_ndt_cal, y_fgd_cal, y_em_cal]),
        y_pred=np.concatenate([p_ndt_cal, p_fgd_cal, p_em_cal]),
    )

    q_ndt = calibrator.get_quantile("NDT_ID")
    q_fgd = calibrator.get_quantile("FGD_EXT")
    q_em = calibrator.get_quantile("EM_SPARSE")  # Guaranteed math.inf

    # Scenario 1: In-distribution NDT
    b1, y1, p1 = _sample_facility_batch(
        rng, n=n_test, rmse=0.199, bias=0.0, target_reduction=target_reduction
    )
    s1 = _evaluate_scenario(
        "S1_in_distribution_ndt",
        "In-distribution NDT calibration & test (RMSE=0.199, unbiased)",
        n_cal_main,
        q_ndt,
        b1,
        y1,
        p1,
        target_reduction,
        monitor,
    )

    # Scenario 2: Biased external FGD (calibrated on its own biased subgroup)
    b2, y2, p2 = _sample_facility_batch(
        rng, n=n_test, rmse=0.323, bias=-0.252, target_reduction=target_reduction
    )
    s2 = _evaluate_scenario(
        "S2_biased_external_fgd",
        "Biased external FGD (RMSE=0.323, MBE=-0.252; own-group calibrated)",
        n_cal_main,
        q_fgd,
        b2,
        y2,
        p2,
        target_reduction,
        monitor,
    )

    # Scenario 3: Distribution shift (calibrated on RMSE=0.199, tested under degraded shift)
    b3, y3, p3 = _sample_facility_batch(
        rng, n=n_test, rmse=0.290, bias=-0.080, target_reduction=target_reduction
    )
    s3 = _evaluate_scenario(
        "S3_distribution_shift",
        "Distribution shift (NDT-calibrated q_hat tested under RMSE=0.290, MBE=-0.080)",
        n_cal_main,
        q_ndt,
        b3,
        y3,
        p3,
        target_reduction,
        monitor,
    )

    # Scenario 4: Unrepresented emerging-market subgroup (n_cal=4 < 9; refuses borrowing)
    b4, y4, p4 = _sample_facility_batch(
        rng, n=n_test, rmse=0.323, bias=-0.252, target_reduction=target_reduction
    )
    s4 = _evaluate_scenario(
        "S4_unrepresented_subgroup",
        "Sparse subgroup (n_cal=4 < 9): refuses cross-group borrowing -> 100% flagged",
        4,
        q_em,
        b4,
        y4,
        p4,
        target_reduction,
        monitor,
    )

    # Scenario 5: Anti-pattern cross-region quantile borrowing (EM borrows NDT's q_hat)
    s5 = _evaluate_scenario(
        "S5_antipattern_cross_region_borrowing",
        "Anti-pattern: sparse biased subgroup borrows in-distribution NDT q_hat",
        n_cal_main,
        q_ndt,
        b4,
        y4,
        p4,
        target_reduction,
        monitor,
    )

    # Calibration sample-size sweep on S1 test set (averaged over 50 draws per n_cal)
    n_trials = 50
    sweep_points: list[CalibrationSizeSweepPoint] = []
    for n_cal in (10, 22, 50, 100, 200):
        qs = []
        covs = []
        flags = []
        fps = []
        for _ in range(n_trials):
            _, yc, pc = _sample_facility_batch(
                rng, n=n_cal, rmse=0.199, bias=0.0, target_reduction=target_reduction
            )
            q_c = split_conformal_quantile(pc - yc, alpha=alpha)
            sm = _evaluate_scenario(
                f"sweep_n{n_cal}",
                f"Calibration size sweep n={n_cal}",
                n_cal,
                q_c,
                b1,
                y1,
                p1,
                target_reduction,
                monitor,
            )
            qs.append(q_c)
            covs.append(sm.empirical_coverage)
            flags.append(sm.conformal_flag_rate)
            fps.append(sm.conformal_false_pass_rate)
        sweep_points.append(
            CalibrationSizeSweepPoint(
                n_cal=n_cal,
                n_trials=n_trials,
                mean_q_hat=float(np.mean(qs)),
                mean_empirical_coverage=float(np.mean(covs)),
                std_empirical_coverage=float(np.std(covs, ddof=1)),
                mean_conformal_flag_rate=float(np.mean(flags)),
                mean_conformal_false_pass_rate=float(np.mean(fps)),
            )
        )

    fa_by_n = {
        n_eval: binomial_kill_switch_false_alarm_prob(
            n_eval, nominal_coverage=1.0 - alpha, kill_threshold=kill_threshold
        )
        for n_eval in (50, 100, 200)
    }

    return ConformalSimulationSuite(
        seed=seed,
        alpha=alpha,
        target_reduction=target_reduction,
        kill_threshold=kill_threshold,
        scenarios=[s1, s2, s3, s4, s5],
        calibration_size_sweep=sweep_points,
        kill_switch_false_alarm_by_n=fa_by_n,
    )
