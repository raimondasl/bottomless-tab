"""Tiny mpmath stand-in on top of decimal (50 digits) - mpmath is not installed in the project env."""
from decimal import Decimal, getcontext


class _MP:
    def __init__(self):
        getcontext().prec = 50

    @property
    def dps(self):
        return getcontext().prec

    @dps.setter
    def dps(self, v):
        getcontext().prec = v


mp = _MP()


def mpf(x):
    return x if isinstance(x, Decimal) else Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def log(x):
    return mpf(x).ln()


def nstr(x, n):
    return f"{float(x):.{n}g}"
