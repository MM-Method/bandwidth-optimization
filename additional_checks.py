"""Further numbers quoted in the article; writes data/additional_checks.csv.

    python additional_checks.py [--workers 4]

For each optimized stencil:
1. the linear program for the next lattice band b + 0.01 pi on the initial 129 points:
   solver status, optimal margin, dual residual and an upper bound of the margin from
   the multipliers, which is negative if the band is infeasible;
2. the design of the accepted band with 97, 150 and 257 instead of 129 initial points:
   largest change of a coefficient after the first and after the second pass;
3. minimum of the coupling polynomial and largest coefficient;
4. largest group-velocity error |d(kappa T_p)/d kappa - 1| in the band;
5. largest error of the decay rate of the primary mode in pure diffusion for kh <= pi/2,
   with the optimized G and the standard H.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

from mmband import optimizer
from mmband.optimizer import (COEFFICIENT_BOUND, P_MIN, START_POINTS, coupling_minima, coupling_rows,
                              fixed_band, symbol_rows, transfer)
from mmband.solver import symbol
from mmband.stencils import OrderSpace
from mmband.tables import DATA, load
from verify_tables import scheme


def next_band(space, eps, band_pi):
    """Status, margin, dual residual and dual upper bound of the margin."""
    m, n, free = space.m, space.n, len(space.free)
    low, high = 1-eps, 1+eps
    B1, B2 = symbol_rows(np.linspace(0, band_pi*np.pi, START_POINTS), m, n)
    z = np.linspace(-1, 1, max(2, m+1))
    accuracy = np.vstack((-(B1+low*B2), B1+high*B2))
    hard = np.vstack((-np.c_[coupling_rows(z, m), np.zeros((len(z), n))], np.eye(m+n), -np.eye(m+n)))
    A = np.vstack((np.c_[accuracy@space.Z, np.ones(len(accuracy))], np.c_[hard@space.Z, np.zeros(len(hard))]))
    rhs = np.r_[np.full(len(B1), -low**2), np.full(len(B1), high**2),
                np.full(len(z), -P_MIN), np.full(2*(m+n), COEFFICIENT_BOUND)]
    rhs = rhs-np.vstack((accuracy, hard))@space.base
    c = np.r_[np.zeros(free), -1.]
    solution = linprog(100*c, A_ub=A, b_ub=rhs, bounds=(None, None), method='highs',
                       options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-10))
    y = np.minimum(solution.ineqlin.marginals/100, 0)
    residual = np.abs(c-A.T@y).max()
    # |eta| <= 10 and |s| <= 1 for every feasible point of interest
    return solution.status, solution.x[-1], residual, -rhs@y+residual*(COEFFICIENT_BOUND*free+1)


def spread(space, eps, band_pi, reference):
    first, second = [], []
    for points in (97, 150, 257):
        optimizer.START_POINTS = points
        a = fixed_band(space, eps, band_pi)
        seeds = [float(v)*np.pi for v in a['validation']['stationary_points']]
        b = fixed_band(space, eps, band_pi, seeds=seeds, final=True)
        for result, store in ((a, first), (b, second)):
            store.append(max(abs(float(F(u)-v)) for u, v in zip(result['coefficients'], reference)))
    optimizer.START_POINTS = START_POINTS
    return max(first), max(second)


def check(case):
    (m, n, order, eps), (band, theta) = case
    space = OrderSpace(m, n, order)
    values = np.array([float(v) for v in theta])
    k, step = np.linspace(.01, band*np.pi, 20001), 1e-5
    speed = lambda x: x*transfer(x, values, m, n)
    group = np.abs((speed(k+step)-speed(k-step))/(2*step)-1).max()
    k = np.linspace(.02, np.pi/2, 2000)
    rate = -np.linalg.eigvals(symbol(k, 1., 0., 1., scheme(m, n, theta))).real.max(axis=1)
    upper = round(band+.01, 2)
    return [m, n, order, eps, band, upper, *next_band(space, eps, upper), *spread(space, eps, band, theta),
            min(v for _, v in coupling_minima(list(values[:m]))), np.abs(values).max(),
            group, group/eps, np.abs(rate/k**2-1).max()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases = [case for case in load().items() if case[0][2] < 2*(case[0][0]+case[0][1])]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, cases))
    names = ['m', 'n', 'order', 'eps', 'accepted_band_pi', 'next_band_pi', 'solver_status', 'margin',
             'dual_residual', 'margin_upper_bound', 'first_pass_spread', 'second_pass_spread', 'min_P',
             'max_coefficient', 'group_velocity_error', 'group_velocity_error_over_eps', 'decay_rate_error']
    with (DATA/'additional_checks.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows([*r[:7], *(f'{v:.6e}' for v in r[7:])] for r in rows)
    for name, column in list(zip(names, zip(*rows)))[6:]:
        print(f'{name:30s} {min(column):.3e} {max(column):.3e}')
    print(len(rows), 'optimized stencils')
