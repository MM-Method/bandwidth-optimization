"""Design one stencil, for example

    python design_stencil.py --m 2 --n 2 --order 2 --eps 0.01
"""
import argparse
from fractions import Fraction

from mmband.optimizer import design
from mmband.extrema import first_threshold
from mmband.stencils import standard_gradient

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--m', type=int, default=2, help='pairs of cell averages')
parser.add_argument('--n', type=int, default=2, help='pairs of point values')
parser.add_argument('--order', type=int, default=2, help='even formal order')
parser.add_argument('--eps', type=float, default=0.01, help='tolerance of |1-T_p|')
args = parser.parse_args()

result = design(args.m, args.n, args.order, args.eps)
names = [f'beta_{r}' for r in range(1, args.m+1)]+[f'gamma_{r}' for r in range(1, args.n+1)]
print(f'accepted band kh/pi = {result["band_pi"]:.2f}, rejected {result["rejected_band_pi"]:.2f}')
print(f'largest error {float(result["validation"]["max_error"]):.6e}, '
      f'{result["bands_tested"]} bands tested in {result["seconds"]:.1f} s')
for name, value in zip(names, result['coefficients']):
    print(f'{name:8s} {float(Fraction(value)):+.15f}   = {value}')
standard = first_threshold(*standard_gradient(args.m, args.n), args.eps)
print(f'standard MMEX{2*(args.m+args.n)}: kh/pi = {standard:.6f}')
