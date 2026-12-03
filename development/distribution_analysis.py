import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(root, 'data', 'FrequencyRegulationData.csv')
FIG_PATH = os.path.join(root, 'documentation', 'dispatch_distribution_15min_vs_1h.png')
SIGN_FIG_PATH = os.path.join(root, 'documentation', 'dispatch_15min_single_sign_windows.png')
ACF_FIG_PATH = os.path.join(root, 'documentation', 'dispatch_autocorrelation.png')

STEP = 4  # seconds per sample


def window_means(data, window_seconds):
    '''
    Computes the mean dispatch [kW] over non-overlapping windows of the given
    length, independently for each day-column, and returns all window means
    concatenated into a single flat Series.
    '''
    block_size = window_seconds // STEP
    means = []
    for col in data.columns:
        series = data[col].dropna()
        n_blocks = len(series) // block_size
        trimmed = series.iloc[:n_blocks * block_size]
        block_means = trimmed.groupby(np.arange(len(trimmed)) // block_size).mean()
        means.append(block_means)
    return pd.concat(means, ignore_index=True)


def single_sign_windows(data, window_seconds):
    '''
    Splits each day-column into non-overlapping windows of the given length
    and identifies windows where every sample is >= 0 and windows where
    every sample is <= 0.

    Return
    ------
    n_windows (int): Total number of windows across all days.
    nonneg_values (np.ndarray): All instantaneous samples from windows where
        every value is >= 0.
    nonpos_values (np.ndarray): All instantaneous samples from windows where
        every value is <= 0.
    '''
    block_size = window_seconds // STEP
    n_windows = 0
    nonneg_values = []
    nonpos_values = []
    for col in data.columns:
        series = data[col].dropna()
        n_blocks = len(series) // block_size
        trimmed = series.iloc[:n_blocks * block_size].to_numpy()
        blocks = trimmed.reshape(n_blocks, block_size)
        n_windows += n_blocks
        nonneg_values.append(blocks[np.all(blocks >= 0, axis=1)].ravel())
        nonpos_values.append(blocks[np.all(blocks <= 0, axis=1)].ravel())
    return n_windows, np.concatenate(nonneg_values), np.concatenate(nonpos_values)


def acf_per_day(data, max_lag_seconds):
    '''
    Computes the autocorrelation function (ACF) independently for each
    day-column, out to the given max lag.

    Return
    ------
    acf_matrix (np.ndarray): Array of shape (n_days, max_lag_samples + 1) with
        one ACF curve per day, normalized so that lag 0 is 1.0.
    '''
    max_lag_samples = max_lag_seconds // STEP
    curves = []
    for col in data.columns:
        x = data[col].dropna().to_numpy()
        x = x - x.mean()
        full = np.correlate(x, x, mode='full')
        r = full[len(x) - 1:len(x) + max_lag_samples]
        curves.append(r / r[0])
    return np.vstack(curves)


def main():
    data = pd.read_csv(DATA_PATH, index_col=[0])

    means_15min = window_means(data, 15 * 60)
    means_1h = window_means(data, 60 * 60)
    means_4h = window_means(data, 4 * 60 * 60)

    stats = pd.concat(
        [means_15min.describe(), means_1h.describe(), means_4h.describe()],
        axis=1,
        keys=['15-min windows', '1-hour windows', '4-hour windows'],
    )
    print(stats)

    n_windows, nonneg_values, nonpos_values = single_sign_windows(data, 15 * 60)
    block_size = (15 * 60) // STEP
    n_all_nonneg = len(nonneg_values) // block_size
    n_all_nonpos = len(nonpos_values) // block_size
    print('\n15-minute window sign analysis:')
    print('Total windows: {}'.format(n_windows))
    print('All values >= 0: {} ({:.1%})'.format(n_all_nonneg, n_all_nonneg / n_windows))
    print('All values <= 0: {} ({:.1%})'.format(n_all_nonpos, n_all_nonpos / n_windows))

    series = [
        (means_15min, '15-min window means', 'tab:blue'),
        (means_1h, '1-hour window means', 'tab:orange'),
        (means_4h, '4-hour window means', 'tab:green'),
    ]
    bins = np.linspace(
        min(s.min() for s, _, _ in series),
        max(s.max() for s, _, _ in series),
        60,
    )

    fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
    for ax, (means, title, color) in zip(axes, series):
        ax.hist(means, bins=bins, density=True, color=color)
        ax.set_title(title)
        ax.set_ylabel('Density')
    axes[-1].set_xlabel('Mean Dispatch [kW]')
    fig.suptitle('Distribution of Window-Averaged Dispatch: 15-min vs 1-hour vs 4-hour')
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    print('\nSaved figure to {}'.format(FIG_PATH))

    sign_fig, sign_axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    sign_axes[0].hist(nonneg_values, bins=60, density=True, color='tab:blue')
    sign_axes[0].set_title('Instantaneous values for positive 15-min windows')
    sign_axes[0].set_ylabel('Density')
    sign_axes[1].hist(nonpos_values, bins=60, density=True, color='tab:red')
    sign_axes[1].set_title('Instantaneous values for negative 15-min windows')
    sign_axes[1].set_ylabel('Density')
    sign_axes[1].set_xlabel('Dispatch [kW]')
    sign_fig.suptitle('Distribution of Instantaneous Dispatch in Single-Sign 15-min Windows')
    sign_fig.tight_layout()
    sign_fig.savefig(SIGN_FIG_PATH, dpi=150)
    print('Saved figure to {}'.format(SIGN_FIG_PATH))

    acf_matrix = acf_per_day(data, 60 * 60)
    mean_acf = acf_matrix.mean(axis=0)
    lo_acf = np.percentile(acf_matrix, 25, axis=0)
    hi_acf = np.percentile(acf_matrix, 75, axis=0)
    lags_min = np.arange(mean_acf.size) * STEP / 60

    print('\nAutocorrelation at key timescales:')
    for minutes in (15, 30, 60):
        idx = round(minutes * 60 / STEP)
        print('Lag {:>2} min: mean ACF = {:.3f}'.format(minutes, mean_acf[idx]))

    acf_fig, acf_ax = plt.subplots(figsize=(8, 5))
    acf_ax.fill_between(lags_min, lo_acf, hi_acf, color='tab:purple', alpha=0.2,
                         label='25th-75th percentile across days')
    acf_ax.plot(lags_min, mean_acf, color='tab:purple', label='Mean ACF across days')
    for minutes in (15, 30, 60):
        idx = round(minutes * 60 / STEP)
        acf_ax.axvline(minutes, color='gray', linestyle='--', linewidth=1)
        acf_ax.annotate(
            '{:.3f}'.format(mean_acf[idx]),
            xy=(minutes, mean_acf[idx]),
            xytext=(5, 8),
            textcoords='offset points',
        )
    acf_ax.set_xlabel('Lag [min]')
    acf_ax.set_ylabel('Autocorrelation')
    acf_ax.set_title('Autocorrelation of Daily Dispatch Signals')
    acf_ax.legend()
    acf_fig.tight_layout()
    acf_fig.savefig(ACF_FIG_PATH, dpi=150)
    print('Saved figure to {}'.format(ACF_FIG_PATH))


if __name__ == '__main__':
    main()
