"""Operations needed to reach a target error in the Gaussian test.

    python cost_comparison.py [--workers 4]

All schemes use the classical Runge-Kutta method. The cost is
    cells x time steps x operations per cell and step (see operations()).
The fully discrete solution is computed wave by wave with the amplification
matrix of the Runge-Kutta method, which gives the result of solver.advance.
A pair (cells, Courant number) reaches the target only if all finer grids and
all smaller time steps of the scan reach it too.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from gaussian_test import A, FINAL_TIME, LENGTH, SIGMA0, VISCOSITIES
from mmband.solver import gaussian_moments, symbol
from mmband.tables import DATA, load
from verify_tables import scheme

CELLS = (*range(16, 102, 2), *range(104, 337, 8))
COURANTS = (.6, .55, .5, .45, .4, .36, .32, .28, .25, .225, .2, .18, .16, .14, .125, .11, .1,
            .09, .08, .07, .0625, .055, .05, .045, .04, .035, .03, .025, .02)
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
SCHEMES = {'MMEX6': (2, 1), 'MMEX8': (2, 2), 'MMEX10': (3, 2), 'MMEX12': (3, 3),
           'MMEX16': (4, 4), 'MMEX20': (5, 5), 'MMEX24': (6, 6),
           '(2,2) TC2-1e-4': (2, 2, 2, 1e-4), '(2,2) TC6-1e-4': (2, 2, 6, 1e-4),
           '(3,3) TC10-1e-4': (3, 3, 10, 1e-4), '(4,4) TC10-1e-4': (4, 4, 10, 1e-4)}


def operations(m, n, nu):
    """Additions and multiplications per cell and Runge-Kutta step, grid factors absorbed.

    Per stage: G 3(m+n)-1, H 3(m+n)+1, point equation 3, flux 3, flux difference 1.
    Without diffusion: G 3(m+n)-1, its factor 1, flux difference 2.
    The Runge-Kutta combinations add 6 per unknown and step.
    """
    return 4*(6*(m+n)+7)+12 if nu else 4*(3*(m+n)+2)+12


def final_error(m, n, s, nu, cells, courants):
    """Largest point-value error for several Courant numbers, with the steps used."""
    h = LENGTH/cells
    x = -LENGTH/2+h*np.arange(cells)
    k = 2*np.pi*np.fft.fftfreq(cells, h)
    U = np.fft.fft(gaussian_moments(x, h, 0., A, nu, SIGMA0, LENGTH), axis=1)
    U[1] *= np.exp(-1j*k*h/2)
    exact = gaussian_moments(x, h, FINAL_TIME, A, nu, SIGMA0, LENGTH)[0]
    M = symbol(k, h, A, nu, s)
    for courant in courants:
        steps = int(np.ceil(FINAL_TIME*A/(courant*h)-1e-9))
        Z = M*FINAL_TIME/steps
        Z2 = Z@Z
        amplification = np.eye(2)+Z+Z2/2+Z2@Z/6+Z2@Z2/24
        with np.errstate(all='ignore'):
            p = np.fft.ifft(np.einsum('kj,jk->k', np.linalg.matrix_power(amplification, steps)[:, 0], U)).real
            error = np.abs(p-exact).max()
        yield courant, steps, error if np.isfinite(error) else np.inf


def scan(case):
    nu, name = case
    m, n, *choice = SCHEMES[name]
    s = scheme(m, n, load()[(m, n, *choice)][1] if choice else None)
    table = [[(error, cells*steps*operations(m, n, nu), cells, courant)
              for courant, steps, error in final_error(m, n, s, nu, cells, COURANTS)] for cells in CELLS]
    error = np.array([[entry[0] for entry in row] for row in table])
    error = np.maximum.accumulate(error[:, ::-1], axis=1)[:, ::-1]      # all smaller time steps
    error = np.maximum.accumulate(error[::-1], axis=0)[::-1]            # all finer grids
    result = []
    for target in TARGETS:
        reached = [table[i][j][1:] for i, j in zip(*np.nonzero(error <= target))]
        if reached:
            result.append((nu, name, operations(m, n, nu), f'{target:.6e}', *min(reached)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        results = [row for rows in pool.map(scan, product(VISCOSITIES, SCHEMES)) for row in rows]
    with (DATA/'cost_comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['nu', 'scheme', 'operations_per_cell_and_step', 'target_error',
                         'operations', 'cells', 'courant'])
        writer.writerows(results)
    for nu in VISCOSITIES:
        print(f'nu = {nu}: 10^6 operations (cells, Courant number) for targets', *TARGETS)
        for name in SCHEMES:
            found = {float(r[3]): r[4:] for r in results if r[0] == nu and r[1] == name}
            print(f'{name:16s}', *(f'{found[t][0]/1e6:7.3f} ({found[t][1]:3d}, {found[t][2]:.3f})'
                                   if t in found else ' '*13+'-'+' '*6 for t in TARGETS))
