"""Maximize the connected bandwidth of T_p at a prescribed tolerance eps.

fixed_band : Algorithm 1 (linear program with constraint exchange)
design     : Algorithm 2 (bisection on the lattice kh/pi = 0.01, 0.02, ...)
"""
import time

import numpy as np
from numpy.polynomial import Chebyshev

from .extrema import Transfer
from .lp import DUAL_TOL, solve_lp
from .stencils import OrderSpace

COEFFICIENT_BOUND = 10.     # |beta_r|, |gamma_r|
P_MIN = 1e-6                # floor of the coupling polynomial
START_POINTS = 129          # initial wavenumbers in [0, b]
MAX_ROUNDS = 40             # constraint-exchange rounds
CHECK_TOL = 2e-13


def coupling_rows(z, m):
    """Rows of P(z) = sum_r beta_r [1 + 2 sum_{s<r} cos(s arccos z)]."""
    angle = np.arccos(np.clip(np.atleast_1d(z), -1, 1))
    rows = np.ones((len(angle), m))
    for r in range(1, m):
        rows[:, r] = rows[:, r-1]+2*np.cos(r*angle)
    return rows


def symbol_rows(k, m, n):
    """Rows of B1 and B2 with respect to theta = (beta, gamma)."""
    k = np.atleast_1d(np.asarray(k, float))
    S = np.sinc(k/(2*np.pi))
    r = np.arange(1, n+1)
    B1 = np.c_[S[:, None]**2*coupling_rows(np.cos(k), m), np.zeros((len(k), n))]
    B2 = np.c_[np.zeros((len(k), m)), -2*r*np.sinc(k[:, None]*r/np.pi)]
    return B1, B2


def transfer(k, theta, m, n):
    """T_p in double precision, free of cancellation."""
    B1, B2 = symbol_rows(k, m, n)
    b1, b2 = B1@theta, B2@theta
    root = np.sqrt(b2*b2+4*b1)
    return np.where(b2 >= 0, (b2+root)/2, 2*b1/np.where(b2 >= 0, 1, root-b2))


def coupling_minima(beta):
    """End points and interior stationary points of P on [-1, 1]."""
    series = Chebyshev([sum(beta)]+[2*sum(beta[j:]) for j in range(1, len(beta))])
    points = [-1., 1.]
    if len(beta) > 2:
        points += [float(z.real) for z in series.deriv().roots()
                   if abs(z.imag) < 1e-8 and -1 < z.real < 1]
    return [(z, float(series(z))) for z in points]


def fixed_band(space, eps, band_pi, decimals=15, seeds=(), final=False):
    """Return a validated stencil for [0, band], or None if the band is infeasible.

    seeds: further wavenumbers kh at which the constraints are imposed from the start.
    final: require the dual residual DUAL_TOL as well. During the bisection it is not
    needed: an accepted stencil is proved feasible by its own validation, whatever the
    solver did, and a rejection uses the bound below.
    """
    m, n = space.m, space.n
    low, high = 1-eps, 1+eps
    cap = band_pi*np.pi
    nodes = np.unique(np.r_[np.linspace(0, cap, START_POINTS), [k for k in seeds if 0 < k < cap]])
    z_nodes = np.linspace(-1, 1, max(2, m+1))
    row_scale = 1.
    for rounds in range(1, MAX_ROUNDS+1):
        B1, B2 = symbol_rows(nodes, m, n)
        accuracy = np.vstack((-(B1+low*B2), B1+high*B2))
        accuracy_rhs = np.r_[np.full(len(nodes), -low**2), np.full(len(nodes), high**2)]
        positivity = -np.c_[coupling_rows(z_nodes, m), np.zeros((len(z_nodes), n))]
        hard = np.vstack((positivity, np.eye(m+n), -np.eye(m+n)))
        hard_rhs = np.r_[np.full(len(z_nodes), -P_MIN), np.full(2*(m+n), COEFFICIENT_BOUND)]
        # Unknowns: free coefficients eta and the common margin s (maximized).
        A = np.vstack((np.c_[accuracy@space.Z, np.ones(len(accuracy))],
                       np.c_[hard@space.Z, np.zeros(len(hard))]))
        rhs = np.r_[accuracy_rhs-accuracy@space.base, hard_rhs-hard@space.base]
        solution = solve_lp(np.r_[np.zeros(len(space.free)), -1.], A*row_scale, rhs*row_scale)
        if solution is None:
            return None
        x, dual_residual, objective_scale = solution
        # The free coefficients are bounded by 10, so a dual residual changes the
        # optimal margin by less than 100 times its size (at most 8 coefficients).
        if x[-1] < -max(CHECK_TOL, 100*dual_residual):
            return None
        if dual_residual > DUAL_TOL and (final or x[-1] < 0):
            raise RuntimeError(f'Dual residual too large: {dual_residual:.2e}')
        exact = space.reconstruct(x[:-1], decimals)
        beta = [float(v) for v in exact[:m]]
        bad = [z for z, value in coupling_minima(beta) if value < P_MIN-CHECK_TOL]
        if bad:
            z_nodes = np.unique(np.r_[z_nodes, bad])
            continue
        check = Transfer(exact[:m], exact[m:]).validate(band_pi, eps)
        if not check['complete']:
            raise RuntimeError('Unresolved stationary points; band not accepted.')
        if check['accepted']:
            return dict(m=m, n=n, order=space.order, eps=eps, band_pi=band_pi,
                        coefficients=[str(v) for v in exact],
                        margin=float(x[-1]), rounds=rounds, dual_residual=float(dual_residual),
                        objective_scale=objective_scale,
                        coupling_minimum=min(v for _, v in coupling_minima(beta)),
                        validation=check)
        enlarged = np.unique(np.r_[nodes, check['violating']])
        if len(enlarged) == len(nodes):
            if row_scale >= 1e6:
                raise RuntimeError('Constraint exchange stalled.')
            row_scale *= 100            # tighten the effective primal tolerance
        nodes = enlarged
    raise RuntimeError('Exchange limit reached.')


def design(m, n, order, eps, step=100, decimals=15):
    """Largest feasible band on the lattice 1/step, with the next point rejected."""
    start = time.perf_counter()
    space = OrderSpace(m, n, order)
    low, high, best, solves, max_rounds = 0, 2*step, None, 0, 0     # T_p(2 pi) = 0: the cap is infeasible
    while high-low > 1:
        middle = (low+high)//2
        trial = fixed_band(space, eps, middle/step, decimals)
        solves += 1
        if trial is None:
            high = middle
        else:
            low, best = middle, trial
            max_rounds = max(max_rounds, trial['rounds'])
    if best is None:
        raise RuntimeError('No lattice band is feasible.')
    # Second pass: impose the constraints also at the stationary points just found.
    first_pass = best['coefficients']
    seeds = [float(v)*np.pi for v in best['validation']['stationary_points']]
    best = fixed_band(space, eps, low/step, decimals, seeds, final=True)
    if best is None:
        raise RuntimeError('The second pass failed.')
    solves += 1
    best.update(rejected_band_pi=high/step, bands_tested=solves,
                first_pass_coefficients=first_pass,
                max_rounds=max(max_rounds, best['rounds']),
                seconds=time.perf_counter()-start)
    return best
