'''
Generates one month of synthetic frequency-regulation dispatch with SynAS and
averages it over each one-hour block.

The month runs from midnight on the first day to midnight on the first day of
the next month, in local time for TIME_ZONE. SynAS produces a 4-second
sequence of that length, which is given local timestamps starting at the
beginning of the month.

Each clock hour is split into its positive and negative directions, each
normalized by the dispatch limit CAPACITY_KW so it lies between 0 and 1:

    positive = mean(max(x, 0)) / CAPACITY_KW
    negative = mean(max(-x, 0)) / CAPACITY_KW

where x is the 4-second dispatch [kW] in that hour. The negative column is a
magnitude, so it is also non-negative. A value of 1 means the hour was at the
limit in that direction throughout, and 0 means it never moved that way.
The net hourly mean is kept for reference: net [kW] = CAPACITY_KW * (positive - negative).

Notes
-----
- SynAS assembles the sequence from randomly chosen measured hours and does not
  model time of day or season, so the time zone only sets the timestamps and
  the hour boundaries. The measured data covers 18:00-22:00 on 143 days in 2016.
- The number of hours accounts for daylight-saving changes, so a month with a
  changeover gets 23 or 25 hours on that day.
'''
import os
import sys

import pandas as pd

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root)

from SynAS.SynAS import dispatcher

MONTH_START = '2026-08-01'
TIME_ZONE = 'US/Mountain'
SEED = 2026
STEP = 4  # seconds per sample, the only step SynAS supports
CAPACITY_KW = 100  # dispatch limit in each direction, used for normalization
OUTPUT_PATH = os.path.join(root, 'development', 'regulation_dispatch_2026-08_hourly_mean.csv')


def month_bounds(month_start, time_zone):
    '''
    Returns the local start and end timestamps of the month.
    '''
    start = pd.Timestamp(month_start, tz=time_zone)
    end = (start.tz_localize(None) + pd.offsets.MonthBegin(1)).tz_localize(time_zone)
    return start, end


def generate_dispatch(start, end, seed):
    '''
    Generates a 4-second SynAS dispatch sequence covering [start, end).

    Return
    ------
    dispatch (pd.Series): Dispatch [kW] indexed by local timestamp.
    '''
    length = int((end - start).total_seconds())
    sequence = dispatcher(length=length, step=STEP, seed=seed).get_sequence()
    if sequence.empty:
        raise RuntimeError('SynAS could not assemble a sequence with seed {}.'.format(seed))
    sequence.index = start + pd.to_timedelta(sequence.index, unit='s')
    sequence.index.name = 'Time ({})'.format(TIME_ZONE)
    return sequence


def hourly_directions(dispatch):
    '''
    Splits each one-hour block into normalized positive and negative
    directions, and checks every block is full.

    Return
    ------
    hourly (pd.DataFrame): One row per hour with the normalized positive
        direction, the normalized negative magnitude and the net mean [kW].
    '''
    expected = 60 * 60 // STEP
    counts = dispatch.resample('1h').count()
    if not (counts == expected).all():
        raise ValueError('Some hourly blocks do not hold {} samples.'.format(expected))
    hourly = pd.DataFrame({
        'Regulation up (normalized)': dispatch.clip(lower=0).resample('1h').mean() / CAPACITY_KW,
        'Regulation down (normalized)': (-dispatch).clip(lower=0).resample('1h').mean() / CAPACITY_KW,
        'Net mean dispatch [kW]': dispatch.resample('1h').mean(),
    })
    hourly.index.name = 'Hour start ({})'.format(TIME_ZONE)
    return hourly


def main():
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 10)
    start, end = month_bounds(MONTH_START, TIME_ZONE)
    dispatch = generate_dispatch(start, end, SEED)
    hourly = hourly_directions(dispatch)
    hourly.to_csv(OUTPUT_PATH)

    print('Period: {} to {}'.format(start, end))
    print('4-second samples: {}'.format(len(dispatch)))
    print('Hourly blocks: {}'.format(len(hourly)))
    print(hourly.describe().round(3))
    print('\nFirst rows:')
    print(hourly.head().round(3))
    print('\nSaved hourly values to {}'.format(OUTPUT_PATH))


if __name__ == '__main__':
    main()
