"""
Plots for assessing a regression model's predictions (e.g., the random forests
trained for scoring). Reads the y_true / y_pred columns written to the
rf_<target>_preds.csv files by rf_model.train_rf.

Adapted from the regression plots in BMLC https://github.com/kspieks/BMLC.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error

_COLOR = "#721f81"  # purple


def draw_parity_plot(y_true, y_pred, title=None, ax=None):
    """
    Scatter predicted vs. true values with a y = x identity line and R^2 / RMSE.

    Args:
        y_true: array of true values.
        y_pred: array of predicted values.
        title: optional axes title (e.g., the target name).
        ax: optional existing matplotlib axes to draw on.

    Returns:
        (fig, ax).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.get_figure()

    ax.scatter(y_true, y_pred, color=_COLOR, alpha=0.6, edgecolor="none")

    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.05 * (hi - lo or 1.0)
    lims = (lo - pad, hi + pad)
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1.5, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    r2 = r2_score(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    ax.set_xlabel("True value")
    ax.set_ylabel("Predicted value")
    ax.set_title(title)
    ax.legend(title=f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.3f}", loc="upper left")
    return fig, ax


def plot_residuals(y_true, y_pred, title=None):
    """
    Plot residuals (y_true - y_pred) vs. predicted value, with a marginal
    histogram of the residuals.

    Args:
        y_true: array of true values.
        y_pred: array of predicted values.
        title: optional figure title.

    Returns:
        (fig, (ax_scatter, ax_hist)).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8, 5), sharey=True, gridspec_kw={"width_ratios": [6, 2]}
    )
    ax1.scatter(y_pred, residuals, color=_COLOR, alpha=0.6, edgecolor="none")
    ax1.axhline(0, color="k", linestyle="--", alpha=0.6)
    limit = 1.1 * float(np.abs(residuals).max() or 1.0)
    ax1.set_ylim(-limit, limit)
    ax1.set_xlabel("Predicted value")
    ax1.set_ylabel("Residual (true - predicted)")

    ax2.hist(residuals, bins=20, orientation="horizontal", color=_COLOR, edgecolor="k")
    ax2.axhline(0, color="k", linestyle="--", alpha=0.6)
    ax2.set_xlabel("Count")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, (ax1, ax2)
