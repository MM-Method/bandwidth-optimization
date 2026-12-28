"""Moving, spreading Gaussian: convergence of standard and optimized schemes.

    python gaussian_test.py [--workers 4]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from mmband.solver import advance, gaussian_moments, symbol
from mmband.tables import DATA, load
from verify_tables import scheme

A, LENGTH, SIGMA0, FINAL_TIME = 1., 20., 0.5, 20.      # one passage through the domain
COURANT = 0.02
CELLS = (30, 35, 40, 45, 50, 60, 80, 90, 120, 240)
VISCOSITIES = (0., 5e-3)
SCHEMES = {'MMEX8': None, 'TC2-1e-2': (2, 1e-2), 'TC2-1e-3': (2, 1e-3), 'TC2-1e-4': (2, 1e-4),
           'TC6-1e-4': (6, 1e-4)}


def get_scheme(name):
    choice = SCHEMES[name]
    return scheme(2, 2, load()[(2, 2)+choice][1] if choice else None)


def exact_in_time(u, t, nu, h, s):
    """Exact solution of the semidiscrete system, wave by wave."""
    N = u.shape[1]
    k = 2*np.pi*np.fft.fftfreq(N, h)
    U = np.fft.fft(u, axis=1)
    shift = np.exp(1j*k*h/2)
    U[1] /= shift
    w, V = np.linalg.eig(symbol(k, h, A, nu, s)*t)
    c = np.linalg.solve(V, U.T[:, :, None])[:, :, 0]*np.exp(w)
    U = np.einsum('kij,kj->ki', V, c).T.copy()
    U[1] *= shift
    return np.fft.ifft(U, axis=1).real


def run(case):
    nu, N, name = case
    h = LENGTH/N
    x = -LENGTH/2+h*np.arange(N)
    steps = int(np.ceil(FINAL_TIME*A/(COURANT*h)-1e-9))
    s = get_scheme(name)
    initial = gaussian_moments(x, h, 0., A, nu, SIGMA0, LENGTH)
    final = advance(initial, A, nu, h, FINAL_TIME/steps, steps, s)
    exact = gaussian_moments(x, h, FINAL_TIME, A, nu, SIGMA0, LENGTH)
    pv, cv = np.abs(final-exact).max(axis=1)
    time_error = np.abs(final-exact_in_time(initial, FINAL_TIME, nu, h, s)).max()
    mass = abs(h*(final[1].sum()-initial[1].sum()))
    return nu, N, name, pv, cv, time_error, mass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases = list(product(VISCOSITIES, CELLS[::-1], SCHEMES))
    with ProcessPoolExecutor(args.workers) as pool:
        results = sorted(pool.map(run, cases), key=lambda r: (r[0], r[1], list(SCHEMES).index(r[2])))
    with (DATA/'gaussian_errors.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['nu', 'cells', 'scheme', 'pv_error', 'cv_error', 'time_error', 'mass_change'])
        writer.writerows([*r[:3], *(f'{v:.6e}' for v in r[3:])] for r in results)
    for r in results:
        print(f'nu={r[0]:<6g} N={r[1]:<4d} {r[2]:9s} PV {r[3]:.3e}  CV {r[4]:.3e}  time {r[5]:.1e}  mass {r[6]:.1e}')
