"""
Number formatting for the logs and result tables of run.py.

Why this exists: every metric is reported twice (see
utils/evaluation.py::compute_metrics) -- on the scaled series, where a z-scored
MSE sits around 0.4, and in the ORIGINAL units of the data, where the magnitude
follows the series. ILI counts illness cases in the hundreds of thousands, which
puts its MSE_orig around 5.8e9. A fixed `%.4f` cannot print both: it either
overflows the column or collapses the small values to 0.0000.
"""

import math

# Outside this band a fixed-point rendering is either too wide for a table
# column or has lost every significant digit, so scientific notation is used.
SCI_HIGH = 1e5
SCI_LOW = 1e-4

MISSING = "-"


def is_number(v):
    """True for a real int/float that is not a bool (bools are ints in Python)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def needs_sci(v, decimals=4):
    """Would fixed-point with `decimals` be unreadable for `v`?"""
    if not is_number(v) or v == 0 or not math.isfinite(v):
        return False
    a = abs(v)
    return a >= SCI_HIGH or a < min(SCI_LOW, 10.0 ** -decimals)


def format_number(v, decimals=4, width=None, missing=MISSING):
    """
    `v` as fixed-point, or scientific when fixed-point would be unreadable.
    Non-numbers (and None) render as `missing`. Right-padded to `width` if given.
    """
    if not is_number(v):
        s = missing if v is None else str(v)
    elif not math.isfinite(v):
        s = "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    elif needs_sci(v, decimals):
        s = f"{v:.{decimals}e}"
    else:
        s = f"{v:.{decimals}f}"
    return s.rjust(width) if width else s


def latex_number(v, decimals=4, missing=MISSING):
    """
    `format_number` typeset for LaTeX: a scientific value becomes
    `$5.7830{\\times}10^{9}$` rather than the `5.7830e+09` that would be printed
    verbatim. Returns a string ready to drop into a table cell.
    """
    if not is_number(v):
        return missing if v is None else str(v)
    if not math.isfinite(v):
        return r"$\mathrm{nan}$" if math.isnan(v) else r"$\infty$"
    if not needs_sci(v, decimals):
        return f"{v:.{decimals}f}"
    mantissa, _, exponent = f"{v:.{decimals}e}".partition("e")
    return rf"${mantissa}{{\times}}10^{{{int(exponent)}}}$"
