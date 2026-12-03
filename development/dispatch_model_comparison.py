'''
Plots the proposed probability model for frequency-regulation dispatch against
the measured data, at 4-second and 15-minute resolution.

Model structure
---------------
Dispatch X [kW] is limited to [-100, 100]. The model treats it as a three-way
choice of side, followed by a separate distribution for the magnitude on the
chosen side:

    X = -100 * Y_neg    with probability p_neg
    X = 0               with probability p_zero
    X = +100 * Y_pos    with probability p_pos

where p_neg + p_zero + p_pos = 1, and each Y is a normalized magnitude |X| / 100.
Each side is fitted only to its own samples, because the two sides have
different levels and spike sizes.

Each Y is a finite mixture of point masses and one continuous Beta component:

    Y = L_k             with probability w_k, for k = 1..K
    Y ~ Beta(a, b)      with probability w_beta

where w_1 + ... + w_K + w_beta = 1. The point masses represent values that the
signal holds exactly or nearly exactly, which a continuous density cannot
reproduce. The Beta component represents the spread of everything else.

The two time resolutions differ only in how the point masses are chosen:

4-second samples (fit_levels_side):
    The instantaneous signal mostly sits on a small set of exact levels. Every
    exact value holding at least LEVEL_MIN_SHARE of a side's samples becomes
    its own point mass, with weight equal to that share. All other samples form
    the remainder used to fit the Beta component. On the negative side, the
    spike at the limit is two levels, -99 and -100.

15-minute window means (fit_spike_side):
    Averaging smears most levels into a continuum, leaving a spike at the
    limit. A single point mass represents all windows with Y >= SPIKE_THRESHOLD
    and sits at the median of those windows. The remaining windows are used to
    fit the Beta component.

In both cases a and b come from the method of moments on the remainder, after
clipping it to [BETA_CLIP, 1 - BETA_CLIP]. For mean m and variance v:

    a = m * c,    b = (1 - m) * c,    c = m * (1 - m) / v - 1

Parameters fitted to FrequencyRegulationData.csv (Beta is on |X| / 100; main()
refits and prints these on every run):

    4-second samples
        Side      P(side)   Point masses [kW]: probability within side       w_beta   Beta(a, b)
        negative  0.562     -9: .218, -10: .065, -90: .034, -99: .367,       .160     (0.91, 1.01)
                            -100: .156
        positive  0.424     10: .189, 50: .016, 60: .229, 70: .029,          .125     (1.00, 1.14)
                            90: .013, 100: .399
        zero      0.014

    15-minute window means
        Side      P(side)   Point mass [kW]: probability within side         w_beta   Beta(a, b)
        negative  0.592     -99.98: .114                                     .886     (0.64, 0.69)
        positive  0.406     100: .156                                        .844     (0.82, 0.85)
        zero      0.002

Limitations
-----------
- The model describes the distribution of values only. Draws from it are
  independent, while the real signal is strongly persistent, so it must not be
  sampled independently at 4 seconds to build a time series. Averaging such a
  series would not reproduce the 15-minute distribution. Each resolution has
  its own fit for this reason.
- The parameters are pooled over all days, but the mix of levels changes from
  month to month and day to day.
- The data covers a 4-hour period of each day, so the model may not represent
  other hours.
- The Beta component spans (0, 1), so at 15 minutes it can place a small amount
  of probability above SPIKE_THRESHOLD, where the data was assigned to the
  point mass.
- The plot compares the model with the same data it was fitted to, so it shows
  how well the structure describes the data, not how well it predicts new days.
'''
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from distribution_analysis import DATA_PATH, root, window_means

FIG_PATH = os.path.join(root, 'documentation', 'dispatch_model_vs_measured.png')

LEVEL_MIN_SHARE = 0.01  # minimum within-side share for a 4-second point mass
SPIKE_THRESHOLD = 0.99  # normalized magnitude treated as the 15-minute spike
BETA_CLIP = 1e-3  # keeps the Beta fit away from the exact ends of [0, 1]
MODEL_SAMPLES = 2_000_000  # draws used to evaluate the model for plotting
SEED = 0

BIN_WIDTH = 5  # [kW]
COLOR_MEASURED = '#2a78d6'
COLOR_MODEL = '#eb6834'
COLOR_SURFACE = '#fcfcfb'
COLOR_TEXT = '#0b0b0b'
COLOR_TEXT_MUTED = '#52514e'
COLOR_GRID = '#e4e3df'


@dataclass
class SideModel:
    '''
    Mixture distribution of normalized magnitude Y = |X| / 100 on one side.

    levels (np.ndarray): Point-mass locations L_k, as normalized magnitudes.
    level_probs (np.ndarray): Point-mass probabilities w_k.
    beta_prob (float): Probability w_beta of the continuous component.
    beta_a (float): Beta shape parameter a.
    beta_b (float): Beta shape parameter b.
    '''
    levels: np.ndarray
    level_probs: np.ndarray
    beta_prob: float
    beta_a: float
    beta_b: float


@dataclass
class DispatchModel:
    '''
    Full signed dispatch model: side probabilities and one SideModel per side.
    '''
    p_neg: float
    p_zero: float
    p_pos: float
    neg: SideModel
    pos: SideModel


def fit_beta_moments(y):
    '''
    Fits Beta(a, b) to normalized magnitudes with the method of moments.

    Return
    ------
    a (float): Beta shape parameter a.
    b (float): Beta shape parameter b.
    '''
    y = np.clip(y, BETA_CLIP, 1 - BETA_CLIP)
    mean, variance = y.mean(), y.var()
    concentration = mean * (1 - mean) / variance - 1
    return mean * concentration, (1 - mean) * concentration


def fit_levels_side(y):
    '''
    Fits one side at 4-second resolution, giving a point mass to every exact
    value holding at least LEVEL_MIN_SHARE of the side's samples.
    '''
    values, counts = np.unique(y, return_counts=True)
    is_level = counts / y.size >= LEVEL_MIN_SHARE
    is_remainder = ~np.isin(y, values[is_level])
    a, b = fit_beta_moments(y[is_remainder])
    return SideModel(values[is_level], counts[is_level] / y.size, is_remainder.mean(), a, b)


def fit_spike_side(y):
    '''
    Fits one side at 15-minute resolution, giving one point mass to all
    windows at or above SPIKE_THRESHOLD.
    '''
    is_spike = y >= SPIKE_THRESHOLD
    a, b = fit_beta_moments(y[~is_spike])
    return SideModel(
        np.array([np.median(y[is_spike])]),
        np.array([is_spike.mean()]),
        1 - is_spike.mean(),
        a,
        b,
    )


def fit_dispatch_model(x, fit_side):
    '''
    Fits the side probabilities and both side distributions.

    Parameters
    ----------
    x (np.ndarray): Measured dispatch values [kW].
    fit_side (callable): Fits a SideModel from normalized magnitudes.

    Return
    ------
    model (DispatchModel): The fitted model.
    '''
    return DispatchModel(
        p_neg=(x < 0).mean(),
        p_zero=(x == 0).mean(),
        p_pos=(x > 0).mean(),
        neg=fit_side(-x[x < 0] / 100),
        pos=fit_side(x[x > 0] / 100),
    )


def sample_side(side, n, rng):
    '''
    Draws n independent normalized magnitudes from a SideModel.
    '''
    probs = np.append(side.level_probs, side.beta_prob)
    component = rng.choice(probs.size, size=n, p=probs / probs.sum())
    is_beta = component == side.levels.size
    y = np.empty(n)
    y[is_beta] = rng.beta(side.beta_a, side.beta_b, is_beta.sum())
    y[~is_beta] = side.levels[component[~is_beta]]
    return y


def sample_dispatch(model, n, rng):
    '''
    Draws n independent dispatch values [kW] from a DispatchModel.
    '''
    probs = np.array([model.p_neg, model.p_zero, model.p_pos])
    n_neg, n_zero, n_pos = rng.multinomial(n, probs / probs.sum())
    samples = np.concatenate([
        -100 * sample_side(model.neg, n_neg, rng),
        np.zeros(n_zero),
        100 * sample_side(model.pos, n_pos, rng),
    ])
    rng.shuffle(samples)
    return samples


def wasserstein_distance(a, b):
    '''
    Approximates the 1-Wasserstein distance [kW] between two samples.
    '''
    probs = (np.arange(20000) + 0.5) / 20000
    return np.abs(np.quantile(a, probs) - np.quantile(b, probs)).mean()


def print_side_parameters(name, side, p_side):
    '''
    Prints the fitted parameters of one side in kW.
    '''
    levels = ', '.join(
        '{:g}: {:.3f}'.format(round(level * 100, 2), prob)
        for level, prob in zip(side.levels, side.level_probs)
    )
    print('{}: P(side) = {:.3f}'.format(name, p_side))
    print('  Point masses [|x| kW: probability]: {}'.format(levels))
    print('  Beta: weight = {:.3f}, a = {:.2f}, b = {:.2f}'.format(
        side.beta_prob, side.beta_a, side.beta_b))


def print_comparison(label, model, measured, modeled):
    '''
    Prints the fitted parameters and a numerical view of the plotted comparison.
    '''
    print('\n=== {} ==='.format(label))
    print_side_parameters('Negative', model.neg, model.p_neg)
    print_side_parameters('Positive', model.pos, model.p_pos)
    print('Zero: P(side) = {:.3f}'.format(model.p_zero))

    rows = {
        'Mean [kW]': (measured.mean(), modeled.mean()),
        'Std [kW]': (measured.std(), modeled.std()),
        'P(x <= -99)': ((measured <= -99).mean(), (modeled <= -99).mean()),
        'P(x >= 99)': ((measured >= 99).mean(), (modeled >= 99).mean()),
    }
    print(pd.DataFrame(rows, index=['Measured', 'Model']).T.round(3))
    print('Wasserstein distance: {:.2f} kW'.format(wasserstein_distance(measured, modeled)))


def style_axis(ax):
    '''
    Applies recessive solid-hairline axes and grid to a panel.
    '''
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(axis='y', color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_TEXT_MUTED, length=0)
    ax.set_xlim(-105, 105)
    ax.set_xticks(np.arange(-100, 101, 50))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def plot_binned(ax, measured, modeled, title):
    '''
    Plots the share of values in each bin, with the model as a stepped outline.
    '''
    edges = np.arange(-100, 100 + BIN_WIDTH, BIN_WIDTH)
    share_measured = np.histogram(measured, bins=edges)[0] / measured.size
    share_modeled = np.histogram(modeled, bins=edges)[0] / modeled.size
    ax.bar(edges[:-1] + BIN_WIDTH / 2, share_measured, width=BIN_WIDTH * 0.8,
           color=COLOR_MEASURED, label='Measured')
    ax.stairs(share_modeled, edges, color=COLOR_MODEL, linewidth=1.6,
              linestyle=(0, (4, 2)), label='Proposed model')
    style_axis(ax)
    ax.set_title(title, loc='left', color=COLOR_TEXT, fontsize=11)
    ax.set_xlabel('Dispatch [kW]', color=COLOR_TEXT_MUTED)
    ax.set_ylabel('Share of values per {} kW bin'.format(BIN_WIDTH), color=COLOR_TEXT_MUTED)


def empirical_cdf(sorted_values, grid):
    '''
    Evaluates the share of sorted values at or below each grid point.
    '''
    return np.searchsorted(sorted_values, grid, side='right') / sorted_values.size


def plot_cdf(ax, measured, modeled, title):
    '''
    Plots both cumulative distributions, where point masses appear as jumps.
    '''
    grid = np.round(np.arange(-100, 100.05, 0.05), 2)
    ax.step(grid, empirical_cdf(np.sort(measured), grid), where='post',
            color=COLOR_MEASURED, linewidth=2)
    ax.step(grid, empirical_cdf(np.sort(modeled), grid), where='post',
            color=COLOR_MODEL, linewidth=1.6, linestyle=(0, (4, 2)))
    style_axis(ax)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, loc='left', color=COLOR_TEXT, fontsize=11)
    ax.set_xlabel('Dispatch [kW]', color=COLOR_TEXT_MUTED)
    ax.set_ylabel('Cumulative share of values', color=COLOR_TEXT_MUTED)


def main():
    data = pd.read_csv(DATA_PATH, index_col=[0])
    rng = np.random.default_rng(SEED)

    timescales = [
        ('4-second samples', data.to_numpy().ravel(), fit_levels_side),
        ('15-minute window means', window_means(data, 15 * 60).to_numpy(), fit_spike_side),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), facecolor=COLOR_SURFACE)
    for row, (label, measured, fit_side) in zip(axes, timescales):
        model = fit_dispatch_model(measured, fit_side)
        modeled = sample_dispatch(model, MODEL_SAMPLES, rng)
        print_comparison(label, model, measured, modeled)
        plot_binned(row[0], measured, modeled, '{}: share by bin'.format(label))
        plot_cdf(row[1], measured, modeled, '{}: cumulative'.format(label))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=2, frameon=False,
               labelcolor=COLOR_TEXT, bbox_to_anchor=(0.985, 0.975))
    fig.suptitle('Proposed dispatch model vs. measured data', x=0.015, y=0.97,
                 ha='left', fontsize=14, color=COLOR_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5, w_pad=2.5)
    fig.savefig(FIG_PATH, dpi=150, facecolor=COLOR_SURFACE)
    print('\nSaved figure to {}'.format(FIG_PATH))


if __name__ == '__main__':
    main()
