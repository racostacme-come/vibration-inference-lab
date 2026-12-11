"""Reproduce the day-one numerical baseline: python -m oscillator_inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm
from . import Oscillator, transition, likelihood

ROOT = Path(__file__).resolve().parents[1]


def baseline():
    protocol = json.loads((ROOT/'oscillator_inference/protocol.json').read_text())
    model = Oscillator(**protocol['model'])
    records = []
    for dt in protocol['base_intervals_seconds'] + [2., 4.]:
        f, q = transition(model, dt)
        ref_q, _ = quad_vec(lambda s: np.outer(expm(model.drift*s)[:, 1],
                                              expm(model.drift*s)[:, 1])*model.forcing**2,
                           0., dt, epsabs=1e-13, epsrel=1e-13)
        fe, qe = transition(model, dt, 'euler')
        records.append({'dt': dt, 'transition_max_error': float(np.max(np.abs(f-expm(model.drift*dt)))),
                        'covariance_max_error': float(np.max(np.abs(q-ref_q))),
                        'euler_transition_error': float(np.max(np.abs(fe-f))),
                        'euler_covariance_error': float(np.max(np.abs(qe-q)))})
    times = [0., .03, .17, .9, 1.7]
    observations = [.1, None, .07, None, -.12]
    likelihoods = {method: likelihood(model, times, observations, protocol['initial_mean'],
                                     protocol['initial_covariance'], method)
                   for method in ['exact', 'euler']}
    sources = ['oscillator_inference/__init__.py', 'oscillator_inference/__main__.py',
               'oscillator_inference/protocol.json', 'tests/test_oscillator_inference.py']
    return {'scope': 'Implementation baseline only; no fitted-damping or physical-validation claim',
            'sha256': {s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
            'transition_checks': records, 'times': times, 'observations': observations,
            'likelihoods': likelihoods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare against versioned baseline')
    parser.add_argument('--output', type=Path, default=ROOT/'results/greybox-baseline.json')
    args = parser.parse_args()
    result = baseline()
    if args.check:
        expected = json.loads(args.output.read_text())
        def compare(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for key in a: compare(a[key], b[key])
            elif isinstance(a, list):
                assert len(a) == len(b)
                for x, y in zip(a, b): compare(x, y)
            elif isinstance(a, float):
                np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-10)
            else:
                assert a == b
        compare(result, expected)
        print('Grey-box baseline hashes and numerical values reproduced')
    else:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
        print(args.output)


if __name__ == '__main__':
    main()
