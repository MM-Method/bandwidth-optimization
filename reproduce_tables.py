"""Design all 48 stencils again and compare them with data/coefficients.csv.

    python reproduce_tables.py [--workers 4] [--support 2 1]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

from mmband.optimizer import design
from mmband.tables import DATA, load


def run(key):
    return key, design(*key)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--support', type=int, nargs=2, metavar=('M', 'N'))
    args = parser.parse_args()
    published = load()
    keys = [k for k in published if not args.support or k[:2] == tuple(args.support)]
    records, failed = [], 0
    with ProcessPoolExecutor(args.workers) as pool:
        for key, result in pool.map(run, keys):
            band, exact = published[key]
            new, first = [list(map(Fraction, result[name])) for name in
                          ('coefficients', 'first_pass_coefficients')]
            result['difference'] = float(max(abs(a-b) for a, b in zip(new, exact)))
            result['second_pass_change'] = float(max(abs(a-b) for a, b in zip(new, first)))
            ok = result['band_pi'] == band and result['difference'] < 1e-11
            failed += not ok
            print(f'({key[0]},{key[1]}) TC{key[2]:<2d} eps={key[3]:<6g} band {result["band_pi"]:.2f} '
                  f'(published {band:.2f})  coefficient difference {result["difference"]:.1e}  '
                  f'{result["seconds"]:5.1f} s  {"ok" if ok else "DIFFERENT"}', flush=True)
            records.append(result)
    name = 'reproduction.json' if not args.support else 'reproduction_m%d_n%d.json' % tuple(args.support)
    (DATA/name).write_text(json.dumps(records, indent=1), encoding='utf-8')
    print(f'{len(records)-failed} of {len(records)} designs reproduced')
    raise SystemExit(failed > 0)
