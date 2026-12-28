"""Order conditions and standard stencils in exact rational arithmetic.

Gradient:   h G_j   = sum_r beta_r (q_{j+r-1/2} - q_{j-r+1/2})
                      - sum_r gamma_r (p_{j+r} - p_{j-r})
Second der: h^2 H_j = d p_j + sum_r b_r (q_{j+r-1/2} + q_{j-r+1/2})
                      + sum_r c_r (p_{j+r} + p_{j-r})
p: point values at x_j, q: cell averages at x_{j+1/2}.
"""
from fractions import Fraction as F
from math import factorial

import numpy as np


def _cell(r, ell):
    """Integral of the monomial x**ell/ell! over cell [r-1, r]."""
    return F(r**(ell+1)-(r-1)**(ell+1), factorial(ell+1))


def gradient_conditions(m, n, order):
    """Rows and right side of the Taylor conditions, degrees 1, 3, ..., order-1."""
    degrees = range(1, order, 2)
    rows = [[2*_cell(r, ell) for r in range(1, m+1)]
            + [-2*F(r**ell, factorial(ell)) for r in range(1, n+1)] for ell in degrees]
    return rows, [F(int(ell == 1)) for ell in degrees]


def reduce_exact(rows, rhs):
    """Reduced row echelon form; returns the augmented matrix and the pivots."""
    aug = [list(row)+[value] for row, value in zip(rows, rhs)]
    pivots, row = [], 0
    for col in range(len(rows[0])):
        pivot = next((r for r in range(row, len(aug)) if aug[r][col]), None)
        if pivot is None:
            continue
        aug[row], aug[pivot] = aug[pivot], aug[row]
        scale = aug[row][col]
        aug[row] = [v/scale for v in aug[row]]
        for r in range(len(aug)):
            if r != row and aug[r][col]:
                factor = aug[r][col]
                aug[r] = [a-factor*b for a, b in zip(aug[r], aug[row])]
        pivots.append(col)
        row += 1
        if row == len(aug):
            break
    if row < len(aug):
        raise ValueError('Dependent order conditions for this support.')
    return aug, pivots


class OrderSpace:
    """All gradient stencils of the given order: theta = base + Z eta (exact)."""
    def __init__(self, m, n, order):
        if order % 2 or not 2 <= order <= 2*(m+n):
            raise ValueError(f'The order must be even and between 2 and {2*(m+n)}.')
        self.m, self.n, self.order = m, n, order
        self.rows, self.rhs = gradient_conditions(m, n, order)
        self.aug, self.pivots = reduce_exact(self.rows, self.rhs)
        self.free = [c for c in range(m+n) if c not in self.pivots]
        base = [F(0)]*(m+n)
        Z = [[F(0)]*len(self.free) for _ in range(m+n)]
        for row, col in enumerate(self.pivots):
            base[col] = self.aug[row][-1]
            Z[col] = [-self.aug[row][c] for c in self.free]
        for j, col in enumerate(self.free):
            Z[col][j] = F(1)
        self.base = np.array([float(v) for v in base])
        self.Z = np.array([[float(v) for v in row] for row in Z]).reshape(m+n, len(self.free))

    def reconstruct(self, eta, decimals=15):
        """Round the free coefficients only; the others follow exactly."""
        theta = [F(0)]*(self.m+self.n)
        for col, value in zip(self.free, eta):
            theta[col] = F(format(float(value), f'.{decimals}f'))
        for row, col in enumerate(self.pivots):
            theta[col] = self.aug[row][-1]-sum((self.aug[row][c]*theta[c] for c in self.free), F(0))
        self.check(theta)
        return theta

    def check(self, theta):
        """Raise unless every Taylor condition holds exactly."""
        for row, value in zip(self.rows, self.rhs):
            if sum((a*b for a, b in zip(row, theta)), F(0)) != value:
                raise ValueError('A Taylor condition is violated.')


def standard_gradient(m, n):
    """Gradient of MMEX[2(m+n)] as exact (beta, gamma)."""
    theta = OrderSpace(m, n, 2*(m+n)).reconstruct([])
    return theta[:m], theta[m:]


def standard_second_derivative(m, n):
    """Second derivative of MMEX[2(m+n)] as exact (d, b, c)."""
    degrees = range(2, 2*(m+n)+1, 2)
    rows = [[2*_cell(r, ell) for r in range(1, m+1)]
            + [2*F(r**ell, factorial(ell)) for r in range(1, n+1)] for ell in degrees]
    aug, _ = reduce_exact(rows, [F(int(ell == 2)) for ell in degrees])
    w = [row[-1] for row in aug]
    return -2*sum(w, F(0)), w[:m], w[m:]
