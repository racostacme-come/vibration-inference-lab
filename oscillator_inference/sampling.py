"""Original synthetic trajectories for the frozen December 11 protocol.

PCG64 standard normals: initial state, successive process increments, then all
measurement errors. Gaps mask the completed observations without changing RNG
draws or timestamps. No private course data are used.
"""
import numpy as np
from . import Oscillator, transition


def timestamps(protocol, interval, case):
    if case not in protocol['sampling_cases'] or interval not in protocol['base_intervals_seconds']:
        raise ValueError('Use a frozen sampling case and base interval')
    multipliers = [1.] if case == 'regular' else protocol['irregular_interval_multipliers']
    duration = protocol['duration_seconds']
    count = int(np.ceil(duration/(interval*min(multipliers))))+1
    # Sum whole multiplier cycles directly instead of accumulating thousands
    # of steps, which can introduce a spurious near-zero interval at 40 s.
    index = np.arange(1, count+1)
    prefix = np.r_[0., np.cumsum(multipliers)]
    raw = interval*((index//len(multipliers))*prefix[-1]+prefix[index % len(multipliers)])
    # Round only schedule construction to 12 decimals: exact gap endpoints and
    # no accidental tiny final interval. Always include t=0 and the horizon.
    raw = np.round(raw, 12)
    return np.r_[0., raw[raw < duration], float(duration)]


def trajectory(protocol, seed, interval, case):
    if seed not in protocol['seeds']:
        raise ValueError('Use a frozen independent trajectory seed')
    model = Oscillator(**protocol['model'])
    t = timestamps(protocol, interval, case)
    rng = np.random.Generator(np.random.PCG64(seed))
    states = np.empty((len(t), 2))
    states[0] = np.asarray(protocol['initial_mean']) + np.linalg.cholesky(
        protocol['initial_covariance']) @ rng.standard_normal(2)
    cache = {}
    for i, dt in enumerate(np.diff(t), 1):
        if dt not in cache:
            f, q = transition(model, dt)
            cache[dt] = f, np.linalg.cholesky(q)
        f, chol = cache[dt]
        states[i] = f @ states[i-1] + chol @ rng.standard_normal(2)
    y = states[:, 0] + model.measurement*rng.standard_normal(len(t))
    if case == 'irregular_gaps':
        for start, end in protocol['gap_seconds_closed']:
            y[(t >= start) & (t <= end)] = np.nan
    return t, y, states
