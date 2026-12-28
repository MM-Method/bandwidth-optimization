"""Read the published coefficients."""
import csv
from fractions import Fraction
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/'data'


def load():
    """{(m, n, order, eps): (band/pi, [exact coefficients])}"""
    designs = {}
    with (DATA/'coefficients.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            key = int(row['m']), int(row['n']), int(row['order']), float(row['eps'])
            designs.setdefault(key, (float(row['band_pi']), []))[1].append(Fraction(row['exact']))
    return designs
