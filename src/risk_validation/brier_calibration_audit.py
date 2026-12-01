"""Model-risk validation via Murphy (1973) Brier decomposition, rank audits,
and temporal holdout sealing.

Implements:
1. Exact Brier score and Murphy (1973) Reliability - Resolution + Uncertainty
   decomposition (with explicit within-bin term when continuous forecasts are
   grouped into bins, so the algebraic identity holds to machine precision).
2. Exact tie-aware ROC AUC via Mann-Whitney rank statistics.
3. Within-window Spearman rank-correlation auditing to detect monotonic
   single-factor models that cannot re-rank an alert queue relative to the raw
   underlying signal.
4. Temporal holdout sealing (`TemporalHoldoutSeal`) with SHA-256 index
   fingerprinting and minimum positive-episode evidentiary guards.
5. A deterministic synthetic walk-forward volatility-alert benchmark showing
   how a model can lower Brier score by ~20% purely through base-rate
   calibration (Reliability) while exhibiting near-zero Resolution, ROC AUC
   below 0.5, and within-window Spearman correlation of 1.000.

References:
    - Brier, G. W. (1950). Verification of forecasts expressed in terms of
      probability. Monthly Weather Review, 78(1), 1-3.
    - Murphy, A. H. (1973). A new vector partition of the probability score.
      Journal of Applied Meteorology, 12(4), 595-600.

Redaction note:
    Demonstrates textbook Murphy decomposition, within-window rank auditing,
    and temporal sealing on a fixed-seed synthetic volatility path. Proprietary
    multi-asset volatility regime signals and live risk-queue routing
    thresholds are withheld from this showcase.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr


@dataclass(frozen=True)
class MurphyDecomposition:
    """Exact Murphy (1973) decomposition of the Brier score.

    Satisfies the exact algebraic identity:
        brier_score == reliability - resolution + uncertainty + within_bin_term

    When ``bin_strategy == "unique"`` (or forecasts are constant within each
    bin), ``within_bin_term == 0.0`` identically.
    """

    brier_score: float
    brier_binned: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_term: float
    base_rate: float
    mean_forecast: float
    n_samples: int
    n_bins_used: int
    bin_strategy: str


@dataclass(frozen=True)
class SpearmanWindowAudit:
    """Summary of within-window Spearman rank correlation against raw signal."""

    windows_evaluated: int
    windows_skipped_constant: int
    min_spearman: float
    max_spearman: float
    median_spearman: float
    per_window_spearman: dict[str, float]


@dataclass(frozen=True)
class HoldoutSealReport:
    """Audit receipt returned when checking a dataset against a temporal seal."""

    seal_date: str
    sealed_row_count: int
    sealed_dates_sha256: str
    unsealed_row_count: int
    positive_episodes_observed: int
    min_positive_episodes: int
    meets_evidence_threshold: bool


class TemporalHoldoutSeal:
    """Locks future timestamps out of evaluation and enforces minimum episodes.

    Prevents silent temporal leakage into a sealed out-of-time test regime
    (e.g., reserving post-2019 crisis data until a single pre-registered
    verification pass) and flags underpowered conclusions when too few distinct
    positive episodes occur in the unsealed validation slice.
    """

    def __init__(
        self,
        seal_date: str | pd.Timestamp,
        min_positive_episodes: int = 3,
    ) -> None:
        if min_positive_episodes < 1:
            raise ValueError("min_positive_episodes must be >= 1.")
        self.seal_date = pd.Timestamp(seal_date)
        self.min_positive_episodes = int(min_positive_episodes)

    def partition_and_seal(
        self,
        frame: pd.DataFrame,
        date_col: str = "date",
        episode_col: str | None = "episode_id",
        label_col: str = "y_true",
    ) -> tuple[pd.DataFrame, HoldoutSealReport]:
        """Split a DataFrame at ``seal_date`` and hash the locked future dates."""
        if date_col not in frame.columns:
            raise KeyError(f"Missing date column: {date_col}")
        dates = pd.to_datetime(frame[date_col])
        unsealed_mask = dates <= self.seal_date
        unsealed = frame.loc[unsealed_mask].copy()
        sealed_dates = dates.loc[~unsealed_mask].sort_values()

        digest = hashlib.sha256(
            "\n".join(d.strftime("%Y-%m-%d") for d in sealed_dates).encode("utf-8")
        ).hexdigest()

        if label_col in unsealed.columns:
            pos_rows = unsealed.loc[unsealed[label_col].astype(int) == 1]
            if episode_col is not None and episode_col in unsealed.columns:
                n_episodes = int(pos_rows[episode_col].dropna().nunique())
            else:
                n_episodes = int(len(pos_rows))
        else:
            n_episodes = 0

        report = HoldoutSealReport(
            seal_date=self.seal_date.strftime("%Y-%m-%d"),
            sealed_row_count=int(len(sealed_dates)),
            sealed_dates_sha256=digest,
            unsealed_row_count=int(len(unsealed)),
            positive_episodes_observed=n_episodes,
            min_positive_episodes=self.min_positive_episodes,
            meets_evidence_threshold=n_episodes >= self.min_positive_episodes,
        )
        return unsealed, report

    def assert_unsealed(
        self, dates: pd.Series | pd.DatetimeIndex | list[str]
    ) -> None:
        """Raise ValueError if any timestamp crosses past the temporal seal."""
        parsed = pd.to_datetime(dates)
        if len(parsed) == 0:
            return
        max_date = parsed.max()
        if max_date > self.seal_date:
            raise ValueError(
                f"Temporal holdout seal violation: observation at "
                f"{max_date.strftime('%Y-%m-%d')} exceeds seal_date "
                f"{self.seal_date.strftime('%Y-%m-%d')}."
            )


def _validate_binary_and_probs(
    y_true: np.ndarray | pd.Series | list[int],
    y_prob: np.ndarray | pd.Series | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional vectors.")
    if y.size == 0 or y.size != p.size:
        raise ValueError("y_true and y_prob must have equal non-zero length.")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("y_true and y_prob cannot contain NaN or infinite values.")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("y_true must contain binary outcomes in {0, 1}.")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("y_prob must lie in [0, 1].")
    return y, p


def brier_score(
    y_true: np.ndarray | pd.Series | list[int],
    y_prob: np.ndarray | pd.Series | list[float],
) -> float:
    """Compute the mean squared probability error (Brier score)."""
    y, p = _validate_binary_and_probs(y_true, y_prob)
    return float(np.mean((p - y) ** 2))


def murphy_brier_decomposition(
    y_true: np.ndarray | pd.Series | list[int],
    y_prob: np.ndarray | pd.Series | list[float],
    n_bins: int = 10,
    bin_strategy: Literal["unique", "quantile", "uniform"] = "quantile",
) -> MurphyDecomposition:
    """Compute the Murphy (1973) Brier score decomposition.

    Parameters
    ----------
    y_true : 1D binary array-like in {0, 1}
    y_prob : 1D probability array-like in [0, 1]
    n_bins : int, default 10
        Number of bins for ``quantile`` or ``uniform`` strategies. Ignored when
        ``bin_strategy == "unique"``.
    bin_strategy : {"unique", "quantile", "uniform"}, default "quantile"
        - ``"unique"``: exact Murphy (1973) partition by distinct forecast
          values (``within_bin_term == 0`` identically).
        - ``"quantile"``: equal-count quantile bins (empty/duplicate edges
          collapsed cleanly).
        - ``"uniform"``: equal-width bins over ``[0, 1]``.

    Notes
    -----
    For any partition into bins :math:`B_1, \\dots, B_K` with bin forecast mean
    :math:`\\bar{p}_k`, bin event frequency :math:`\\bar{y}_k`, and global event
    frequency :math:`\\bar{y}`:

    .. math::
        \\text{BS} = \\text{REL} - \\text{RES} + \\text{UNC} + \\text{WBT}

    where

    .. math::
        \\text{REL} = \\frac{1}{N} \\sum_k n_k (\\bar{p}_k - \\bar{y}_k)^2, \\quad
        \\text{RES} = \\frac{1}{N} \\sum_k n_k (\\bar{y}_k - \\bar{y})^2, \\quad
        \\text{UNC} = \\bar{y}(1 - \\bar{y})

    and :math:`\\text{WBT} = \\frac{1}{N} \\sum_k \\sum_{i \\in B_k}
    [(p_i - \\bar{p}_k)^2 - 2(p_i - \\bar{p}_k)(y_i - \\bar{y}_k)]` captures
    residual within-bin forecast variation (identically zero when forecasts are
    constant within each bin).
    """
    y, p = _validate_binary_and_probs(y_true, y_prob)
    if bin_strategy not in ("unique", "quantile", "uniform"):
        raise ValueError("bin_strategy must be 'unique', 'quantile', or 'uniform'.")
    if bin_strategy != "unique" and n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    n = y.size
    y_bar = float(np.mean(y))
    bs_raw = float(np.mean((p - y) ** 2))
    uncertainty = y_bar * (1.0 - y_bar)

    if bin_strategy == "unique":
        _, bin_ids = np.unique(p, return_inverse=True)
    elif bin_strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    else:  # quantile
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p, quantiles))
        if edges.size <= 2:
            bin_ids = np.zeros(n, dtype=int)
        else:
            bin_ids = np.clip(
                np.digitize(p, edges[1:-1], right=False), 0, edges.size - 2
            )

    reliability = 0.0
    resolution = 0.0
    within_bin_term = 0.0
    n_bins_used = 0

    for b in np.unique(bin_ids):
        mask = bin_ids == b
        n_k = int(np.sum(mask))
        if n_k == 0:
            continue
        n_bins_used += 1
        p_k = p[mask]
        y_k = y[mask]
        p_bar_k = float(np.mean(p_k))
        y_bar_k = float(np.mean(y_k))

        reliability += (n_k / n) * (p_bar_k - y_bar_k) ** 2
        resolution += (n_k / n) * (y_bar_k - y_bar) ** 2
        dp = p_k - p_bar_k
        dy = y_k - y_bar_k
        within_bin_term += float(np.sum(dp**2 - 2.0 * dp * dy)) / n

    brier_binned = reliability - resolution + uncertainty
    return MurphyDecomposition(
        brier_score=bs_raw,
        brier_binned=float(brier_binned),
        reliability=float(reliability),
        resolution=float(resolution),
        uncertainty=float(uncertainty),
        within_bin_term=float(within_bin_term),
        base_rate=y_bar,
        mean_forecast=float(np.mean(p)),
        n_samples=int(n),
        n_bins_used=n_bins_used,
        bin_strategy=bin_strategy,
    )


def roc_auc_score_exact(
    y_true: np.ndarray | pd.Series | list[int],
    y_score: np.ndarray | pd.Series | list[float],
) -> float:
    """Compute exact tie-aware ROC AUC via the Mann-Whitney U statistic."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size or y.size == 0:
        raise ValueError("y_true and y_score must be non-empty 1D vectors of equal length.")
    if not np.isfinite(y).all() or not np.isfinite(s).all():
        raise ValueError("Inputs cannot contain NaN or infinite values.")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("y_true must contain binary labels in {0, 1}.")

    pos_mask = y == 1.0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC is undefined when y_true contains only one class.")

    ranks = rankdata(s, method="average")
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def within_window_spearman_audit(
    frame: pd.DataFrame,
    window_col: str,
    raw_signal_col: str,
    prob_col: str,
) -> SpearmanWindowAudit:
    """Measure within-window Spearman rank correlation between raw signal and model probability.

    A monotonic single-factor logistic model refitted once per window yields
    ``rho == 1.000`` inside every non-degenerate window, proving it cannot
    re-order the alert queue relative to the raw signal within that window.
    """
    for col in (window_col, raw_signal_col, prob_col):
        if col not in frame.columns:
            raise KeyError(f"Missing required column: {col}")

    per_window: dict[str, float] = {}
    skipped = 0
    for window_key, grp in frame.groupby(window_col, sort=True):
        sig = grp[raw_signal_col].to_numpy(dtype=float)
        prb = grp[prob_col].to_numpy(dtype=float)
        if sig.size < 2 or np.ptp(sig) == 0.0 or np.ptp(prb) == 0.0:
            skipped += 1
            continue
        rho = float(spearmanr(sig, prb).statistic)
        if np.isfinite(rho):
            per_window[str(window_key)] = rho
        else:
            skipped += 1

    if not per_window:
        raise ValueError("No non-degenerate windows available for Spearman audit.")

    values = np.array(list(per_window.values()), dtype=float)
    return SpearmanWindowAudit(
        windows_evaluated=len(per_window),
        windows_skipped_constant=skipped,
        min_spearman=float(np.min(values)),
        max_spearman=float(np.max(values)),
        median_spearman=float(np.median(values)),
        per_window_spearman=per_window,
    )


def _fit_l2_logistic_1d(
    x: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-2,
    non_negative_slope: bool = True,
) -> tuple[float, float]:
    """Fit 1D L2-regularized logistic regression: sigmoid(b0 + b1 * x).

    When ``non_negative_slope=True``, enforces economic monotonicity ``b1 >= 0``
    so sparse calm trailing windows fall back to a constant base rate rather
    than fitting an inverted negative volatility slope.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mean_x = float(np.mean(x_arr))
    std_x = float(np.std(x_arr))
    if std_x < 1e-12:
        p = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
        return float(np.log(p / (1.0 - p))), 0.0

    z = (x_arr - mean_x) / std_x

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        logits = np.clip(a + b * z, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        # Numerically stable binary cross-entropy + L2 penalty on slope only
        nll = np.mean(np.logaddexp(0.0, logits) - y_arr * logits) + 0.5 * l2_reg * (b**2)
        diff = (probs - y_arr) / z.size
        grad_a = float(np.sum(diff))
        grad_b = float(np.sum(diff * z) + l2_reg * b)
        return float(nll), np.array([grad_a, grad_b], dtype=float)

    p0 = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
    init = np.array([np.log(p0 / (1.0 - p0)), 0.1], dtype=float)
    if non_negative_slope:
        res = minimize(
            loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (0.0, None)],
        )
    else:
        res = minimize(loss_and_grad, init, jac=True, method="BFGS")
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    slope = b_hat / std_x
    intercept = a_hat - slope * mean_x
    return intercept, slope


@dataclass(frozen=True)
class ModelAuditMetrics:
    """Calibration and discrimination summary for one volatility forecaster."""

    name: str
    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_term: float
    roc_auc: float
    mean_predicted_prob: float
    realised_event_rate: float
    positive_day_squared_error_share: float


@dataclass(frozen=True)
class VolatilityAuditReport:
    """Full output of the synthetic walk-forward volatility calibration audit."""

    seed: int
    n_anchors: int
    n_positive_anchors: int
    n_daily_eval: int
    n_daily_positives: int
    threshold_false_alarm_anchors: int
    threshold_hits_anchors: int
    brier_reduction_vs_two_state_pct: float
    brier_reduction_vs_constant_pct: float
    oracle_constant_brier: float
    constant_metrics: ModelAuditMetrics
    two_state_metrics: ModelAuditMetrics
    continuous_logit_metrics: ModelAuditMetrics
    daily_logit_roc_auc: float
    daily_signal_roc_auc: float
    spearman_audit: SpearmanWindowAudit
    holdout_seal: HoldoutSealReport


def run_synthetic_volatility_calibration_demo(
    seed: int = 42,
) -> VolatilityAuditReport:
    """Run a deterministic synthetic walk-forward volatility alert benchmark.

    Constructs a synthetic daily implied-volatility proxy (2006-2021) where:
    - The trailing 2006-2013 period contains high-volatility stress regimes
      with a strong positive slope between implied volatility and subsequent
      21-day high-volatility episodes (base rate ~7.5%).
    - The 2014-2019 out-of-sample validation period is predominantly calmer,
      features sporadic false alarms where the implied-vol proxy exceeds 20
      without breaching the high-vol threshold, and experiences two sudden
      shock episodes erupting from calm pre-event readings (implied vol 12-18).
    - Post-2019 observations (2020-2021) are sealed via ``TemporalHoldoutSeal``.

    Reproducibly illustrates why a quarterly-refitted continuous logistic model
    can reduce Brier score by ~20% vs. a two-state hard-threshold rule purely
    via base-rate calibration (Reliability) while possessing near-zero
    Resolution, inverted early-warning discrimination (ROC AUC < 0.5), and
    identical within-window rankings (Spearman rho = 1.000).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2006-01-03", "2021-12-31")
    n_days = len(dates)

    # Synthetic AR(1) implied-volatility proxy with regime-dependent dynamics
    signal = np.empty(n_days, dtype=float)
    signal[0] = 15.0
    is_turbulent_history = dates < pd.Timestamp("2014-01-01")
    is_sealed_future = dates > pd.Timestamp("2019-12-31")

    for t in range(1, n_days):
        if is_turbulent_history[t]:
            mean_level = 20.5 if (2008 <= dates[t].year <= 2011) else 15.5
            shock_sd = 2.4 if (2008 <= dates[t].year <= 2011) else 1.3
        elif is_sealed_future[t]:
            mean_level = 24.0 if dates[t].year == 2020 else 18.0
            shock_sd = 2.6
        else:
            mean_level = 14.8
            shock_sd = 1.75
        signal[t] = np.clip(
            mean_level + 0.90 * (signal[t - 1] - mean_level) + rng.normal(0.0, shock_sd),
            9.5,
            65.0,
        )

    # Inject choppy false-alarm spikes above 20 during 2014-2019 validation
    # that stay below the realised high-volatility threshold.
    eval_indices = np.where((dates >= "2014-01-01") & (dates <= "2019-12-31"))[0]
    false_alarm_centers = eval_indices[np.linspace(60, len(eval_indices) - 90, 9, dtype=int)]
    for center in false_alarm_centers:
        signal[center - 2 : center + 4] = np.clip(
            rng.uniform(20.6, 25.5, size=6), 20.5, 28.0
        )

    # Binary target: whether next-21-trading-day realised volatility breaches threshold
    y_true = np.zeros(n_days, dtype=int)
    episode_id = np.full(n_days, np.nan)

    # Historical training period (2006-2013): convex implied-vol tail risk curve
    # (low ~1% event probability during calm VIX=12-16, steep jump above 22)
    hist_mask = dates < pd.Timestamp("2014-01-01")
    hist_prob = 1.0 / (1.0 + np.exp(-(-8.2 + 0.30 * signal[hist_mask])))
    y_hist = (rng.random(int(np.sum(hist_mask))) < hist_prob).astype(int)
    y_true[hist_mask] = y_hist

    # Validation period (2014-2019): two sudden shocks erupting from calm regimes
    # Episode A (mid-2015, 10 trading days falling between 21-session anchor dates)
    # Episode B (late-2018, straddling one 21-session anchor date)
    eval_start = int(eval_indices[0])
    # Anchor grid: every 21 trading sessions inside 2014-2019
    anchor_positions = eval_indices[::21]
    # Place Episode A strictly between anchor 18 and anchor 19 (10 trading days)
    ep_a_start = int(anchor_positions[18]) + 4
    ep_a_end = ep_a_start + 10
    signal[ep_a_start:ep_a_end] = rng.uniform(11.8, 15.2, size=10)
    y_true[ep_a_start:ep_a_end] = 1
    episode_id[ep_a_start:ep_a_end] = 1.0

    # Place Episode B on a single anchor date late in the validation period
    ep_b_anchor = int(anchor_positions[-12])
    signal[ep_b_anchor - 2 : ep_b_anchor + 2] = rng.uniform(12.5, 15.5, size=4)
    y_true[ep_b_anchor] = 1
    episode_id[ep_b_anchor] = 2.0

    # Sealed post-2019 crisis period (never used during scoring)
    sealed_mask = dates > pd.Timestamp("2019-12-31")
    y_true[sealed_mask] = (signal[sealed_mask] > 28.0).astype(int)

    full_df = pd.DataFrame(
        {
            "date": dates,
            "quarter": dates.to_period("Q").astype(str),
            "vol_signal": signal,
            "y_true": y_true,
            "episode_id": episode_id,
        }
    )

    # Apply temporal holdout seal at 2019-12-31 before any out-of-sample scoring
    seal = TemporalHoldoutSeal(seal_date="2019-12-31", min_positive_episodes=3)
    unsealed_df, seal_report_full = seal.partition_and_seal(full_df)
    seal.assert_unsealed(unsealed_df["date"])

    # Walk-forward quarterly refit over 2014Q1-2019Q4 using trailing 8-year window
    eval_df = unsealed_df.loc[unsealed_df["date"] >= "2014-01-01"].copy()
    p_const = np.zeros(len(eval_df), dtype=float)
    p_two_state = np.zeros(len(eval_df), dtype=float)
    p_logit = np.zeros(len(eval_df), dtype=float)

    for q_label, q_grp in eval_df.groupby("quarter", sort=True):
        q_start = q_grp["date"].min()
        train_start = q_start - pd.DateOffset(years=8)
        # Strict causal buffer: leave 21 trading days gap before quarter start
        train_slice = unsealed_df.loc[
            (unsealed_df["date"] >= train_start) & (unsealed_df["date"] < q_start)
        ].iloc[:-21]

        x_tr = train_slice["vol_signal"].to_numpy(dtype=float)
        y_tr = train_slice["y_true"].to_numpy(dtype=float)
        x_te = q_grp["vol_signal"].to_numpy(dtype=float)

        # 1. Constant rolling base rate
        base_p = float(np.mean(y_tr))
        # 2. Two-state hard threshold (signal > 20 vs <= 20)
        hi_mask = x_tr > 20.0
        lo_mask = ~hi_mask
        p_hi = float(np.mean(y_tr[hi_mask])) if np.any(hi_mask) else base_p
        p_lo = float(np.mean(y_tr[lo_mask])) if np.any(lo_mask) else base_p
        # 3. Continuous 1D L2-regularized logistic calibration
        b0, b1 = _fit_l2_logistic_1d(x_tr, y_tr, l2_reg=0.05)
        probs_logit = 1.0 / (1.0 + np.exp(-np.clip(b0 + b1 * x_te, -30.0, 30.0)))

        idx_pos = eval_df.index.get_indexer(q_grp.index)
        p_const[idx_pos] = base_p
        p_two_state[idx_pos] = np.where(x_te > 20.0, p_hi, p_lo)
        p_logit[idx_pos] = probs_logit

    eval_df["p_constant"] = p_const
    eval_df["p_two_state"] = p_two_state
    eval_df["p_logit"] = p_logit

    # Non-overlapping 21-session anchor sample (matching non-overlapping evaluation horizons)
    anchor_dates = set(dates[anchor_positions])
    anchor_df = eval_df.loc[eval_df["date"].isin(anchor_dates)].copy()
    _, anchor_seal_report = seal.partition_and_seal(
        pd.concat(
            [anchor_df, full_df.loc[full_df["date"] > seal.seal_date]],
            ignore_index=True,
        )
    )

    y_anc = anchor_df["y_true"].to_numpy(dtype=int)
    y_day = eval_df["y_true"].to_numpy(dtype=int)

    def _summarize(name: str, probs_anc: np.ndarray, strategy: Literal["unique", "quantile"]) -> ModelAuditMetrics:
        dec = murphy_brier_decomposition(y_anc, probs_anc, n_bins=5, bin_strategy=strategy)
        auc = roc_auc_score_exact(y_anc, probs_anc)
        sq_err = (probs_anc - y_anc) ** 2
        pos_share = float(np.sum(sq_err[y_anc == 1]) / np.sum(sq_err))
        return ModelAuditMetrics(
            name=name,
            brier_score=dec.brier_score,
            reliability=dec.reliability,
            resolution=dec.resolution,
            uncertainty=dec.uncertainty,
            within_bin_term=dec.within_bin_term,
            roc_auc=auc,
            mean_predicted_prob=dec.mean_forecast,
            realised_event_rate=dec.base_rate,
            positive_day_squared_error_share=pos_share,
        )

    const_m = _summarize("ConstantBaseRate", anchor_df["p_constant"].to_numpy(), "quantile")
    two_m = _summarize("TwoStateThreshold(>20)", anchor_df["p_two_state"].to_numpy(), "quantile")
    logit_m = _summarize("ContinuousLogit", anchor_df["p_logit"].to_numpy(), "quantile")

    spearman_res = within_window_spearman_audit(
        eval_df,
        window_col="quarter",
        raw_signal_col="vol_signal",
        prob_col="p_logit",
    )

    oracle_p = float(np.mean(y_anc))
    oracle_brier = oracle_p * (1.0 - oracle_p)
    red_vs_two = 100.0 * (two_m.brier_score - logit_m.brier_score) / two_m.brier_score
    red_vs_const = 100.0 * (const_m.brier_score - logit_m.brier_score) / const_m.brier_score

    anc_alerts = anchor_df["vol_signal"] > 20.0
    threshold_false_alarms = int(np.sum(anc_alerts & (anchor_df["y_true"] == 0)))
    threshold_hits = int(np.sum(anc_alerts & (anchor_df["y_true"] == 1)))

    return VolatilityAuditReport(
        seed=seed,
        n_anchors=int(len(anchor_df)),
        n_positive_anchors=int(np.sum(y_anc)),
        n_daily_eval=int(len(eval_df)),
        n_daily_positives=int(np.sum(y_day)),
        threshold_false_alarm_anchors=threshold_false_alarms,
        threshold_hits_anchors=threshold_hits,
        brier_reduction_vs_two_state_pct=float(red_vs_two),
        brier_reduction_vs_constant_pct=float(red_vs_const),
        oracle_constant_brier=float(oracle_brier),
        constant_metrics=const_m,
        two_state_metrics=two_m,
        continuous_logit_metrics=logit_m,
        daily_logit_roc_auc=roc_auc_score_exact(y_day, eval_df["p_logit"].to_numpy()),
        daily_signal_roc_auc=roc_auc_score_exact(y_day, eval_df["vol_signal"].to_numpy()),
        spearman_audit=spearman_res,
        holdout_seal=anchor_seal_report,
    )
