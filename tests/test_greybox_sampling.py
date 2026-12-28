"""Frozen sampling, gap masking and reproducibility contracts."""
import json
from pathlib import Path
import numpy as np
import pytest
from oscillator_inference.sampling import timestamps, trajectory

PROTOCOL = json.loads((Path(__file__).resolve().parents[1]/'oscillator_inference/protocol.json').read_text())


@pytest.mark.parametrize('interval', PROTOCOL['base_intervals_seconds'])
def test_schedule_and_paired_gaps(interval):
    t, y, states = trajectory(PROTOCOL, 1101, interval, 'irregular')
    tg, yg, sg = trajectory(PROTOCOL, 1101, interval, 'irregular_gaps')
    np.testing.assert_array_equal(t, tg)
    np.testing.assert_array_equal(states, sg)
    gap = np.zeros(len(t), dtype=bool)
    for start, end in PROTOCOL['gap_seconds_closed']:
        gap |= (t >= start) & (t <= end)
    assert np.array_equal(np.isnan(yg), gap)
    np.testing.assert_array_equal(yg[~gap], y[~gap])
    assert t[0] == 0. and t[-1] == 40. and np.all(np.diff(t)>0)
    np.testing.assert_allclose(np.diff(t)[:8], interval*np.tile([.7, 1.3, .9, 1.1], 2), atol=1e-12)
    regular = timestamps(PROTOCOL, interval, 'regular')
    np.testing.assert_allclose(np.diff(regular), interval, atol=1e-12)
    for a, b in zip((t, y, states), trajectory(PROTOCOL, 1101, interval, 'irregular')):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(y, trajectory(PROTOCOL, 1102, interval, 'irregular')[1])


def test_unfrozen_design_rejected():
    with pytest.raises(ValueError): timestamps(PROTOCOL, .2, 'regular')
    with pytest.raises(ValueError): timestamps(PROTOCOL, .1, 'unknown')
    with pytest.raises(ValueError): trajectory(PROTOCOL, 0, .1, 'regular')
