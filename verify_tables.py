"""Check the published coefficients without the optimizer.

1. exact Taylor conditions, 2. |1-T_p| at all stationary points with 60 and 85
digits, 3. |1-T_p| from the eigenvalues of the 2x2 symbol on a dense grid,
4. semidiscrete stability with the standard second derivative for cell Peclet
numbers from 0 to 1e4, and the resulting Runge-Kutta limits.
"""
import csv

import mpmath as mp
import numpy as np

from mmband.extrema import Transfer
from mmband.solver import symbol
from mmband.stencils import OrderSpace, standard_gradient, standard_second_derivative
from mmband.tables import DATA, load


def scheme(m, n, theta=None):
    beta, gamma = (theta[:m], theta[m:]) if theta else standard_gradient(m, n)
    d, b, c = standard_second_derivative(m, n)
    return [[float(v) for v in beta], [float(v) for v in gamma], float(d),
            [float(v) for v in b], [float(v) for v in c]]


def dense_error(s, band_pi, points=20001):
    """Largest |1-T_p| from the symbol; T_p is the eigenvalue nearest to 1."""
    k = np.linspace(1e-3, band_pi*np.pi, points)
    speeds = 1j*np.linalg.eigvals(symbol(k, 1., 1., 0., s))/k[:, None]
    return np.abs(speeds-1).min(axis=1).max()


def stability(s):
    k = np.linspace(1e-3, np.pi, 1001)
    growth = -np.inf
    for peclet in np.r_[0, np.logspace(-3, 4, 57)]:      # a h/nu
        a, nu = (peclet, 1.) if peclet <= 1 else (1., 1/peclet)
        growth = max(growth, np.linalg.eigvals(symbol(k, 1., a, nu, s)).real.max())
    speed = np.abs(np.linalg.eigvals(symbol(k, 1., 1., 0., s))).max()
    decay = -np.linalg.eigvals(symbol(k, 1., 0., 1., s)).real.min()
    return growth, 8**.5/speed, 2.785293563/decay


if __name__ == '__main__':
    rows = []
    for (m, n, order, eps), (band, theta) in load().items():
        OrderSpace(m, n, order).check(theta)
        model = Transfer(theta[:m], theta[m:])
        result = model.validate(band, eps)
        assert result['accepted'], (m, n, order, eps)
        again = model.validate(band, eps, dps=85, root_digits=40)
        shift = abs(mp.mpf(again['max_error'])-mp.mpf(result['max_error']))
        s = scheme(m, n, theta)
        dense = dense_error(s, band)
        assert again['accepted'] and shift < 1e-35 and dense <= eps
        growth, courant, fourier = stability(s)
        assert growth < 1e-12
        rows.append([m, n, order, eps, band, result['max_error'][:20],
                     float(mp.mpf(result['max_error_k_over_pi'])), f'{dense:.10e}',
                     f'{float(shift):.1e}', len(result['stationary_points']),
                     f'{courant:.4f}', f'{fourier:.4f}'])
        print(f'({m},{n}) TC{order:<2d} eps={eps:<6g} ok  max error {float(result["max_error"]):.4e}  '
              f'Co<{courant:.3f}  Fo<{fourier:.4f}', flush=True)
    with (DATA/'verification.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['m', 'n', 'order', 'eps', 'band_pi', 'max_error', 'max_error_k_over_pi',
                         'dense_grid_error', 'shift_60_to_85_digits', 'stationary_points',
                         'Co_limit_convection', 'Fo_limit_diffusion'])
        writer.writerows(rows)
    for m, n in ((2, 1), (2, 2), (3, 3), (4, 4)):
        growth, courant, fourier = stability(scheme(m, n))
        print(f'standard MMEX{2*(m+n)}: Co<{courant:.4f}  Fo<{fourier:.4f}')
    print(f'{len(rows)} designs verified')
