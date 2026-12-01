"""Deterministic sequence-of-returns risk simulator for decumulation portfolios.

Models fixed nominal start-of-year cash withdrawals with a non-borrowing
depletion guard:

    paid_t = min(C, W_{t-1})
    W_t    = (W_{t-1} - paid_t) * (1 + r_t)

where C = W_0 * withdrawal_rate is the scheduled annual withdrawal.

Public reference data:
    Aswath Damodaran (NYU Stern), "Historical Returns on Stocks, Bonds and
    Bills", column "S&P 500 (includes dividends)", calendar years 2000-2024.
    https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from numbers import Real
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

# Frozen public annual total returns (including dividends) for the S&P 500,
# calendar years 2000-2024, retaining the source's two-decimal percentage
# precision in decimal form.
SP500_DAMODARAN_2000_2024_CSV = """year,total_return
2000,-0.0903
2001,-0.1185
2002,-0.2197
2003,0.2836
2004,0.1074
2005,0.0483
2006,0.1561
2007,0.0548
2008,-0.3655
2009,0.2594
2010,0.1482
2011,0.0210
2012,0.1589
2013,0.3215
2014,0.1352
2015,0.0138
2016,0.1177
2017,0.2161
2018,-0.0423
2019,0.3121
2020,0.1802
2021,0.2847
2022,-0.1804
2023,0.2606
2024,0.2488
"""


def load_sp500_reference_returns() -> pd.Series:
    """Return the 2000-2024 S&P 500 annual total return reference series."""
    frame = pd.read_csv(StringIO(SP500_DAMODARAN_2000_2024_CSV))
    return frame.set_index("year")["total_return"]


@dataclass(frozen=True)
class SequenceRiskResult:
    """Deterministic outputs from comparing a return sequence and its reverse."""

    supplied_path: np.ndarray
    reversed_path: np.ndarray
    supplied_ending: float
    reversed_ending: float
    ending_gap: float
    supplied_shortfall: float
    reversed_shortfall: float
    mean_return: float
    sample_std: float
    annual_withdrawal: float
    initial_wealth: float
    withdrawal_rate: float
    no_withdrawal_peak: float
    n_years: int


def _validate_inputs(
    annual_returns: Sequence[float] | np.ndarray | pd.Series,
    withdrawal_rate: float,
    initial_wealth: float,
) -> tuple[np.ndarray, float, float]:
    """Validate inputs strictly before running cash-flow calculations."""
    if not isinstance(annual_returns, (list, tuple, np.ndarray, pd.Series)):
        raise TypeError(
            "annual_returns must be a list, tuple, numpy.ndarray, or pandas.Series."
        )

    # Reject booleans explicitly before numpy coerces True/False into 1.0/0.0.
    if isinstance(annual_returns, (list, tuple)):
        if any(isinstance(v, (bool, np.bool_)) for v in annual_returns):
            raise TypeError(
                "annual_returns must contain real numbers, not strings or booleans."
            )
    elif isinstance(annual_returns, pd.Series):
        if any(isinstance(v, (bool, np.bool_)) for v in annual_returns.tolist()):
            raise TypeError(
                "annual_returns must contain real numbers, not strings or booleans."
            )
    elif isinstance(annual_returns, np.ndarray):
        if annual_returns.dtype == np.bool_ or (
            annual_returns.dtype == object
            and any(isinstance(v, (bool, np.bool_)) for v in annual_returns.ravel())
        ):
            raise TypeError(
                "annual_returns must contain real numbers, not strings or booleans."
            )

    try:
        raw = np.asarray(annual_returns)
    except ValueError as error:
        raise ValueError("annual_returns must be a one-dimensional vector.") from error

    if raw.ndim != 1:
        raise ValueError("annual_returns must be one-dimensional, not a table.")
    if raw.dtype.kind not in "iuf":
        raise TypeError(
            "annual_returns must contain real numbers, not strings or booleans."
        )

    returns = raw.astype(float, copy=True)
    if returns.size < 2:
        raise ValueError("annual_returns needs at least two annual observations.")
    if not np.isfinite(returns).all():
        raise ValueError("annual_returns cannot contain missing or infinite values.")
    if (returns < -1.0).any():
        raise ValueError("A simple return cannot be below -1 (-100%).")

    for name, value in (
        ("withdrawal_rate", withdrawal_rate),
        ("initial_wealth", initial_wealth),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(
                f"{name} must be a real number, not a string or boolean."
            )
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

    w_rate = float(withdrawal_rate)
    w_init = float(initial_wealth)
    if not 0.0 <= w_rate <= 1.0:
        raise ValueError("withdrawal_rate must be between 0 and 1, e.g. 0.04.")
    if w_init <= 0.0:
        raise ValueError("initial_wealth must be greater than zero.")

    return returns, w_rate, w_init


def simulate_sequence_risk(
    annual_returns: Sequence[float] | np.ndarray | pd.Series,
    withdrawal_rate: float = 0.04,
    initial_wealth: float = 100_000.0,
) -> SequenceRiskResult:
    """Simulate wealth paths for a return sequence and its exact reverse.

    A fixed nominal amount ``C = initial_wealth * withdrawal_rate`` is withdrawn
    at the START of each year, capped at the available balance so an empty
    account remains at zero and cannot borrow. That year's simple return is
    then applied to the remaining balance.
    """
    returns, w_rate, w_init = _validate_inputs(
        annual_returns, withdrawal_rate, initial_wealth
    )

    sequences = (returns, returns[::-1])
    annual_cash = w_init * w_rate
    balances = np.zeros((2, returns.size + 1), dtype=float)
    balances[:, 0] = w_init
    shortfalls = np.zeros(2, dtype=float)
    no_withdrawal_peak = w_init

    for scenario, sequence in enumerate(sequences):
        reference_balance = w_init
        for year, annual_return in enumerate(sequence, start=1):
            opening_balance = balances[scenario, year - 1]
            paid = min(annual_cash, opening_balance)
            shortfalls[scenario] += annual_cash - paid
            with np.errstate(over="ignore", invalid="ignore"):
                balances[scenario, year] = (opening_balance - paid) * (
                    1.0 + annual_return
                )
                reference_balance *= 1.0 + annual_return
            if not np.isfinite(balances[scenario, year]) or not np.isfinite(
                reference_balance
            ):
                raise ValueError(
                    "Inputs produce balances too large to represent. Use smaller values."
                )
            no_withdrawal_peak = max(no_withdrawal_peak, reference_balance)

    supplied_end = float(balances[0, -1])
    reversed_end = float(balances[1, -1])
    return SequenceRiskResult(
        supplied_path=balances[0].copy(),
        reversed_path=balances[1].copy(),
        supplied_ending=supplied_end,
        reversed_ending=reversed_end,
        ending_gap=abs(reversed_end - supplied_end),
        supplied_shortfall=float(shortfalls[0]),
        reversed_shortfall=float(shortfalls[1]),
        mean_return=float(returns.mean()),
        sample_std=float(returns.std(ddof=1)),
        annual_withdrawal=float(annual_cash),
        initial_wealth=w_init,
        withdrawal_rate=w_rate,
        no_withdrawal_peak=float(no_withdrawal_peak),
        n_years=int(returns.size),
    )


def sequence_risk_compare(
    annual_returns: Sequence[float] | np.ndarray | pd.Series,
    withdrawal_rate: float = 0.04,
    initial_wealth: float = 100_000.0,
) -> Figure:
    """Compare portfolio balance paths for a return sequence and its reverse.

    Returns a two-panel Matplotlib ``Figure`` (paths over elapsed years and
    ending-balance bars) using a shared no-withdrawal vertical axis ceiling so
    withdrawal-on and withdrawal-off runs remain directly comparable.
    """
    res = simulate_sequence_risk(
        annual_returns=annual_returns,
        withdrawal_rate=withdrawal_rate,
        initial_wealth=initial_wealth,
    )

    colours = ["#C05746", "#147D92"]
    names = ["Supplied order", "Reversed order"]
    paths = [res.supplied_path, res.reversed_path]

    fig, (path_ax, end_ax) = plt.subplots(
        1,
        2,
        figsize=(12, 5.8),
        gridspec_kw={"width_ratios": [3, 1.2]},
        sharey=True,
    )
    years = np.arange(res.n_years + 1)
    for idx, name in enumerate(names):
        path_ax.plot(
            years,
            paths[idx],
            label=name,
            color=colours[idx],
            linewidth=2.6,
            linestyle=["-", "--"][idx],
        )

    path_ax.set(
        xlabel="Elapsed years (0 = starting balance)",
        ylabel="Portfolio balance (USD)",
        xlim=(0, res.n_years),
    )
    path_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    path_ax.legend(frameon=False, loc="upper left", fontsize=11)
    path_ax.set_title("Balance over time", loc="left", fontsize=13, pad=12)

    ending = [res.supplied_ending, res.reversed_ending]
    bars = end_ax.bar([0, 1], ending, color=colours, width=0.56)
    end_ax.set_xticks([0, 1], ["Supplied\norder", "Reversed\norder"])
    end_ax.set_title("Ending balance", loc="left", fontsize=13, pad=12)
    end_ax.bar_label(
        bars, labels=[f"{value:,.0f}" for value in ending], padding=6, fontsize=11
    )

    for ax in (path_ax, end_ax):
        ax.set_ylim(0, res.no_withdrawal_peak * 1.18)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#E1E5E8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10)

    fig.suptitle(
        "Same returns, different order",
        x=0.09,
        ha="left",
        fontsize=19,
        fontweight="bold",
        color="#172D3C",
    )
    fig.text(
        0.09,
        0.895,
        f"Start: USD {res.initial_wealth:,.0f}. Annual withdrawal: USD "
        f"{res.annual_withdrawal:,.0f} ({res.withdrawal_rate * 100:g}% of initial "
        "wealth), before returns.",
        fontsize=11,
    )
    fig.text(
        0.09,
        0.095,
        f"Ending gap: USD {res.ending_gap:,.0f}. Both orders: mean return "
        f"{res.mean_return:.2%}; annual standard deviation {res.sample_std:.2%}.",
        fontsize=11,
    )
    if max(res.supplied_shortfall, res.reversed_shortfall) > 0:
        note = (
            f"Unfunded withdrawals: supplied USD {res.supplied_shortfall:,.0f}; "
            f"reversed USD {res.reversed_shortfall:,.0f}. Empty accounts stay at zero."
        )
    else:
        note = (
            "All scheduled withdrawals funded in both orders. "
            "Reversal is hypothetical. No inflation, fees or tax."
        )
    fig.text(0.09, 0.045, note, fontsize=10, color="#556570")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.78, wspace=0.15)
    return fig
