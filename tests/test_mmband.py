"""Fast checks:  python -m unittest discover -s tests -t ."""
import unittest
from fractions import Fraction as F

import mpmath as mp
import numpy as np

from cost_comparison import final_error
from mmband.extrema import Evaluator, K, cos, first_threshold, isolate, sin
from mmband.optimizer import design
from mmband.solver import advance, gaussian_moments, rhs
from mmband.stencils import OrderSpace, standard_gradient, standard_second_derivative
from mmband.tables import load
from verify_tables import scheme


class Tests(unittest.TestCase):
    def test_standard_stencils(self):
        self.assertEqual(standard_gradient(2, 2), ([F(5, 2), F(7, 54)], [F(8, 9), F(1, 36)]))
        self.assertEqual(standard_second_derivative(1, 1), (F(-12), [F(15, 2)], [F(-3, 2)]))
        self.assertEqual(standard_second_derivative(2, 2),
                         (F(-15), [F(1439, 144), F(31, 144)], [F(-8, 3), F(-1, 24)]))

    def test_exact_algebra(self):
        mp.mp.dps = 50
        f = (sin(2)+K*cos(3))*(cos(1)-K*K)
        value, slope = Evaluator(f).value, Evaluator(f.diff()).value
        for x in (mp.mpf('.8'), mp.mpf('2.2')):
            self.assertLess(abs(value(x)-(mp.sin(2*x)+x*mp.cos(3*x))*(mp.cos(x)-x*x)), 1e-45)
            self.assertLess(abs(slope(x)-mp.diff(value, x)), 1e-40)

    def test_root_isolation(self):
        found = isolate(sin(7), 2.9)
        self.assertTrue(found['complete'])
        self.assertEqual(len(found['roots']), 6)

    def test_multiple_root_is_not_accepted(self):
        found = isolate(sin(1)**2, 3.5, dps=50, root_digits=12, taylor_order=12, max_nodes=500)
        self.assertFalse(found['complete'])

    def test_known_threshold(self):
        # beta = 1, gamma = 0: T_p = sin(kappa/2)/(kappa/2)
        x = first_threshold([1], [], 0.01)*np.pi
        self.assertAlmostEqual(np.sin(x/2)/(x/2), 0.99, places=13)

    def test_published_taylor_conditions(self):
        for (m, n, order, _), (_, theta) in load().items():
            OrderSpace(m, n, order).check(theta)

    def test_design(self):
        result = design(2, 1, 4, 0.01)
        band, theta = load()[2, 1, 4, 0.01]
        self.assertEqual(result['band_pi'], band)
        for a, b in zip(result['coefficients'], theta):
            self.assertAlmostEqual(float(F(a)-b), 0, places=11)

    def test_conservation(self):
        d, b, c = standard_second_derivative(2, 2)
        beta, gamma = standard_gradient(2, 2)
        scheme = [[float(v) for v in x] for x in (beta, gamma)]+[float(d)]+[[float(v) for v in x] for x in (b, c)]
        u = np.random.default_rng(1).normal(size=(2, 40))
        self.assertLess(abs(rhs(u, 1., .01, .1, scheme)[1].sum()), 1e-10)

    def test_wavewise_runge_kutta(self):
        s = scheme(2, 2)
        cells, nu, h = 30, .005, 20/30
        (_, steps, error), = final_error(2, 2, s, nu, cells, (.25,))
        x = -10+h*np.arange(cells)
        final = advance(gaussian_moments(x, h, 0., 1., nu, .5, 20.), 1., nu, h, 20/steps, steps, s)
        exact = gaussian_moments(x, h, 20., 1., nu, .5, 20.)
        self.assertAlmostEqual(error, np.abs(final-exact)[0].max(), places=12)


if __name__ == '__main__':
    unittest.main()
