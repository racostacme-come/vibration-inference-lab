"""Source-bound native validation, not the fitted-damping ensemble.

python -m oscillator_inference.native_validation [--check] [--output PATH]
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm
from . import Oscillator, transition, likelihood
from . import native
from .sampling import trajectory

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['cpp/greybox.h', 'cpp/greybox.cpp', 'cpp/test_greybox.cpp', 'CMakeLists.txt',
           'oscillator_inference/__init__.py', 'oscillator_inference/native.py',
           'oscillator_inference/sampling.py', 'oscillator_inference/native_validation.py',
           'oscillator_inference/protocol.json', 'tests/test_native_greybox.py',
           'tests/test_greybox_sampling.py']


def scaled_error(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError('Invalid comparison arrays')
    return float(np.max(np.abs(a-b)/np.maximum(1., np.abs(b))))


def experiment():
    protocol = json.loads((ROOT/'oscillator_inference/protocol.json').read_text())
    transitions, trajectories = [], []
    for damping in [0., .05, .999999, 1., 1.000001, 2.]:
        model = Oscillator(2., damping, .7, .05)
        for dt in [0., 1e-7, .01, .5, 2., 1000.]:
            f, q = native.transition(model, dt)
            fp, qp = transition(model, dt)
            # For long intervals use analytic stationarity/undamped formula;
            # quadrature of a 1000-second oscillatory path is unnecessary here.
            if dt == 1000.:
                if damping:
                    qref = np.diag([.7**2/(4*damping*2.**3), .7**2/(4*damping*2.)])
                else:
                    w = 2.; s2 = .7**2
                    qref = s2*np.array([[(dt/2-np.sin(2*w*dt)/(4*w))/w**2,
                                         np.sin(w*dt)**2/(2*w**2)],
                                        [np.sin(w*dt)**2/(2*w**2), dt/2+np.sin(2*w*dt)/(4*w)]])
            else:
                qref = quad_vec(lambda s: np.outer(expm(model.drift*s)[:, 1],
                                                   expm(model.drift*s)[:, 1])*.7**2,
                                0., dt, epsabs=1e-13, epsrel=1e-13)[0]
            transitions.append({'damping': damping, 'dt': dt,
                'F_reference_scaled_error': scaled_error(f, expm(model.drift*dt)),
                'Q_reference_scaled_error': scaled_error(q, qref),
                'F_backend_scaled_error': scaled_error(f, fp),
                'Q_backend_scaled_error': scaled_error(q, qp)})
    model = Oscillator(**protocol['model'])
    for interval in protocol['base_intervals_seconds']:
        for case in protocol['sampling_cases']:
            t, y, _ = trajectory(protocol, protocol['seeds'][0], interval, case)
            for method in ['exact', 'euler']:
                args = model, t, y, protocol['initial_mean'], protocol['initial_covariance'], method
                result, reference = native.likelihood(*args), likelihood(*args)
                errors = {key: scaled_error(result[key], reference[key]) for key in result}
                trajectories.append({'interval': interval, 'case': case, 'method': method,
                    'seed': protocol['seeds'][0], 'rows': len(t),
                    'observed_count': result['observed_count'],
                    'log_likelihood': result['log_likelihood'],
                    'final_mean': result['final_mean'], 'final_covariance': result['final_covariance'],
                    'backend_scaled_errors': errors})
    maximum = max([r[k] for r in transitions for k in r if k.endswith('_error')] +
                  [v for r in trajectories for v in r['backend_scaled_errors'].values()])
    if not np.isfinite(maximum) or maximum > 1e-10:
        raise ValueError(f'Native verification gate failed: {maximum}')
    return {'schema_version': 1, 'scope': 'Implementation verification at fixed true damping; one frozen seed per case. No fitted ensemble, performance or physical validity claim.',
            'sha256': {s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in SOURCES},
            'transition_cases': transitions, 'trajectory_cases': trajectories,
            'maximum_scaled_error': maximum, 'acceptance_tolerance': 1e-10}


def compare(actual, expected):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys(): raise ValueError('Evidence keys differ')
        for key in actual: compare(actual[key], expected[key])
    elif isinstance(actual, list):
        if len(actual) != len(expected): raise ValueError('Evidence lengths differ')
        for a, b in zip(actual, expected): compare(a, b)
    elif isinstance(actual, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    elif actual != expected:
        raise ValueError('Evidence value or source hash differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'results/greybox-native.json')
    args = parser.parse_args()
    result = experiment()
    if args.check:
        compare(result, json.loads(args.output.read_text()))
        print('Native source hashes and complete numerical evidence reproduced')
    else:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
        print(args.output)
    print('Maximum scaled error:', result['maximum_scaled_error'])


if __name__ == '__main__':
    main()
