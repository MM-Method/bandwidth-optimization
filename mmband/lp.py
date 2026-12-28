"""HiGHS linear program with a dual check on the original objective scale.

HiGHS accepts dual feasibility tolerances down to 1e-10 only. Multiplying the
objective by 100 makes this equal to 1e-12 in original units. The multipliers
are scaled back and checked independently; if the residual exceeds DUAL_TOL the
program is solved again with a larger scale. The caller decides what to do with a
residual that stays above DUAL_TOL (see optimizer.fixed_band).
"""
import numpy as np
from scipy.optimize import linprog

PRIMAL_TOL = 1e-9
DUAL_TOL = 1e-12
HIGHS_DUAL_TOL = 1e-10


def solve_lp(c, A_ub, b_ub):
    """min c.x subject to A_ub x <= b_ub with free variables."""
    c = np.asarray(c, float)
    best = None
    for scale in (1e2, 1e3, 1e4):
        res = linprog(c*scale, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method='highs',
                      options=dict(primal_feasibility_tolerance=PRIMAL_TOL,
                                   dual_feasibility_tolerance=HIGHS_DUAL_TOL))
        if res.status == 2:
            return None
        if not res.success:
            raise RuntimeError(res.message)
        y = res.ineqlin.marginals/scale          # nonpositive in SciPy's convention
        residual = max(np.abs(c-A_ub.T@y).max(), y.max(initial=0.))
        if best is None or residual < best[1]:
            best = res.x, residual, scale
        if residual <= DUAL_TOL:
            break
    return best
