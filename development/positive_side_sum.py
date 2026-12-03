'''
Builds the distribution of a sum of independent draws from the positive side of
the proposed dispatch model, at 4-second and 15-minute resolution.

All values are unitless. Each draw is Y_pos = dispatch / (100 kW), which lies
between 0 and 1, where Y_pos is the positive-side mixture defined in
dispatch_model_comparison.py: point masses at fitted levels plus one Beta
component. The quantity studied here is

    S = c * (Y_1 + Y_2 + ... + Y_N)

with Y_1..Y_N independent and identically distributed, and with the number of
draws N and scale factor c set for each entry in SERIES. S ranges from 0 to
c * N. Each distribution is estimated by Monte Carlo with N_SUMS sums, and the
sample mean and standard deviation are checked against the exact values:

    E[Y]   = sum(w_k * L_k) + w_beta * a / (a + b)
    E[Y^2] = sum(w_k * L_k^2) + w_beta * a * (a + 1) / ((a + b) * (a + b + 1))
    E[S]   = c * N * E[Y]
    Std[S] = c * sqrt(N * (E[Y^2] - E[Y]^2))

Limitations
-----------
- Every draw is conditioned on being positive, so the sum contains no negative
  or zero draws and P(side) from the full model plays no part.
- The draws are independent. Consecutive values of the real signal are strongly
  persistent, and identical copies of one signal are fully dependent, so
  neither would follow this distribution. Dependence would widen it.
'''
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from dispatch_model_comparison import (
    COLOR_MEASURED,
    COLOR_MODEL,
    COLOR_SURFACE,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    fit_dispatch_model,
    fit_levels_side,
    fit_spike_side,
    sample_side,
    style_axis,
)
from distribution_analysis import DATA_PATH, root, window_means

FIG_PATH = os.path.join(root, 'documentation', 'positive_side_sum_20_draws.png')

N_DRAWS = 20  # independent draws in each sum, plotted as bars
N_DRAWS_OVERLAY = 10  # independent draws in each sum, plotted as outlines
OVERLAY_SCALE = 2  # factor applied to every draw in the scaled overlay
COLOR_SCALED = '#1baf7a'

# The series with no linestyle is drawn as bars and the others as outlines.
# label_row stacks mean labels for series whose means coincide.
SERIES = [
    {'label': '{} draws'.format(N_DRAWS), 'n_draws': N_DRAWS, 'scale': 1,
     'color': COLOR_MEASURED, 'linestyle': None, 'label_row': 0},
    {'label': '{} draws'.format(N_DRAWS_OVERLAY), 'n_draws': N_DRAWS_OVERLAY, 'scale': 1,
     'color': COLOR_MODEL, 'linestyle': (0, (4, 2)), 'label_row': 0},
    {'label': '{} draws, each x{}'.format(N_DRAWS_OVERLAY, OVERLAY_SCALE), 'n_draws': N_DRAWS_OVERLAY,
     'scale': OVERLAY_SCALE, 'color': COLOR_SCALED, 'linestyle': 'solid', 'label_row': 1},
]
N_SUMS = 1_000_000  # Monte Carlo sums used to estimate the distribution
BIN_WIDTH = 0.1  # unitless
SEED = 0


def sample_sums(side, n_draws, n_sums, rng):
    '''
    Draws sums of independent normalized values from a SideModel.

    Parameters
    ----------
    side (SideModel): Distribution of one normalized magnitude Y.
    n_draws (int): Number of independent draws in each sum.
    n_sums (int): Number of sums to generate.
    rng (np.random.Generator): Random number generator.

    Return
    ------
    sums (np.ndarray): Array of n_sums unitless sums.
    '''
    draws = sample_side(side, n_draws * n_sums, rng)
    return draws.reshape(n_sums, n_draws).sum(axis=1)


def exact_sum_moments(side, n_draws):
    '''
    Computes the exact mean and standard deviation of the unitless sum.
    '''
    a, b = side.beta_a, side.beta_b
    mean = (side.level_probs * side.levels).sum() + side.beta_prob * a / (a + b)
    second_moment = (side.level_probs * side.levels ** 2).sum() + (
        side.beta_prob * a * (a + 1) / ((a + b) * (a + b + 1))
    )
    return n_draws * mean, np.sqrt(n_draws * (second_moment - mean ** 2))


def print_summary(label, sums, exact_mean, exact_std):
    '''
    Prints summary statistics of the sum and its check against exact moments.
    '''
    print('\n=== {} ==='.format(label))
    print('Mean: {:.3f} (exact {:.3f})'.format(sums.mean(), exact_mean))
    print('Std:  {:.3f} (exact {:.3f})'.format(sums.std(), exact_std))
    percentiles = (1, 5, 25, 50, 75, 95, 99)
    values = np.percentile(sums, percentiles)
    for percentile, value in zip(percentiles, values):
        print('P{:<2d}: {:.2f}'.format(percentile, value))


def plot_sums(ax, sums_by_label, label, x_limits):
    '''
    Plots the share of sums per bin for every series, with each mean marked
    and labeled.

    Parameters
    ----------
    ax (matplotlib.axes.Axes): Panel to draw on.
    sums_by_label (dict): Maps each series label to its array of sums.
    label (str): Panel title.
    x_limits (tuple): Lower and upper x-axis limits.
    '''
    # Bins are centered on multiples of BIN_WIDTH, because sums made only of
    # point-mass levels land on those multiples and would otherwise straddle edges.
    max_sum = max(series['n_draws'] * series['scale'] for series in SERIES)
    n_bins = round(max_sum / BIN_WIDTH) + 1
    edges = (np.arange(n_bins + 1) - 0.5) * BIN_WIDTH
    for series in SERIES:
        sums = sums_by_label[series['label']]
        # Scaling stretches the spacing of point-mass sums, so the bins widen by
        # the same factor. Dividing by it keeps shares per BIN_WIDTH comparable.
        series_edges = edges * series['scale']
        shares = np.histogram(sums, bins=series_edges)[0] / sums.size / series['scale']
        if series['linestyle'] is None:
            ax.bar(series_edges[:-1] + BIN_WIDTH / 2, shares, width=BIN_WIDTH * 0.8,
                   color=series['color'], label=series['label'])
        else:
            ax.stairs(shares, series_edges, color=series['color'], linewidth=1.6,
                      linestyle=series['linestyle'], label=series['label'])
    style_axis(ax)
    ax.set_xticks(np.arange(0, max_sum + 1, 2))
    ax.set_xlim(*x_limits)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    for series in SERIES:
        mean = sums_by_label[series['label']].mean()
        ax.axvline(mean, color=COLOR_TEXT, linewidth=1)
        ax.annotate('{}: mean {:.2f}'.format(series['label'], mean), xy=(mean, 1),
                    xycoords=('data', 'axes fraction'), xytext=(6, -2 - 13 * series['label_row']),
                    textcoords='offset points', va='top', color=COLOR_TEXT, fontsize=9)
    ax.set_title(label, loc='left', color=COLOR_TEXT, fontsize=11)
    ax.set_ylabel('Share of sums per {:g}-wide bin'.format(BIN_WIDTH), color=COLOR_TEXT_MUTED)


def main():
    data = pd.read_csv(DATA_PATH, index_col=[0])
    rng = np.random.default_rng(SEED)

    timescales = [
        ('4-second fit', data.to_numpy().ravel(), fit_levels_side),
        ('15-minute fit', window_means(data, 15 * 60).to_numpy(), fit_spike_side),
    ]

    results = []
    for label, measured, fit_side in timescales:
        side = fit_dispatch_model(measured, fit_side).pos
        sums_by_label = {}
        for series in SERIES:
            n_draws, scale = series['n_draws'], series['scale']
            sums = scale * sample_sums(side, n_draws, N_SUMS, rng)
            exact_mean, exact_std = exact_sum_moments(side, n_draws)
            print_summary('{}, {}'.format(label, series['label']), sums, scale * exact_mean, scale * exact_std)
            sums_by_label[series['label']] = sums
        results.append((label, sums_by_label))

    all_sums = [sums for _, sums_by_label in results for sums in sums_by_label.values()]
    low = min(np.percentile(sums, 0.01) for sums in all_sums)
    high = max(np.percentile(sums, 99.99) for sums in all_sums)
    x_limits = (np.floor(low), np.ceil(high))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, facecolor=COLOR_SURFACE)
    for ax, (label, sums_by_label) in zip(axes, results):
        plot_sums(ax, sums_by_label, label, x_limits)
    axes[-1].set_xlabel('Sum of independent draws, each normalized by 100 kW (unitless)',
                        color=COLOR_TEXT_MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=3, frameon=False,
               labelcolor=COLOR_TEXT, bbox_to_anchor=(0.985, 0.985))
    fig.suptitle('Sums of normalized positive-side draws', x=0.015, y=0.98,
                 ha='left', fontsize=14, color=COLOR_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.0)
    fig.savefig(FIG_PATH, dpi=150, facecolor=COLOR_SURFACE)
    print('\nSaved figure to {}'.format(FIG_PATH))


if __name__ == '__main__':
    main()
