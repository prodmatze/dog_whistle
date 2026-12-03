import math
import numpy as np


def validate_and_return_symbol_length(sample_rate, symbol_duration):
    """
    Make sure the chosen sample_rate and symbol_duration result in a whole whole Integer for the symbol duration
    """
    symbol_length = sample_rate * symbol_duration
    # reject NaN, infinity, and negative lengths before rounding.
    if not math.isfinite(symbol_length) or symbol_length <= 0:
        raise ValueError("Invalid samples-per-symbol length.")

    count = round(symbol_length)  # nearest whole sample count
    # allow up to 1e-9 (a billionth) samples of roundoff when checking that count.
    # needed because of pythons funky floating-point arithmetic
    if count < 1 or not math.isclose(symbol_length, count, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Symbol duration must give a whole sample count.")

    return count
