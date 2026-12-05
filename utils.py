import math
import numpy as np


def validate_and_return_symbol_length(sample_rate, symbol_duration):
    """
    Make sure the chosen sample_rate and symbol_duration result in a whole whole Integer for the symbol duration
    """
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Invalid Sample-Rate")
    if not math.isfinite(symbol_duration) or symbol_duration <= 0:
        raise ValueError("Invalid Symbol-Duration")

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


def validate_signal(signal):
    if not isinstance(signal, np.ndarray):
        raise TypeError("Signal must be numpy array")
    if signal.ndim != 1:
        raise ValueError(f"Expected one-dimensional signal, got shape: {signal.shape}")
    if signal.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"Expected integer or floating-point samples in signal, got {signal.dtype}"
        )
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or infinity")
