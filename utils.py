import math
import numpy as np
import soundfile as sf
import os


### VALIDATION ###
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


### FILE IMPORT/EXPORT ###


def import_signal_from_audio_file(path):
    """
    Turn audio-file into sample-array
    Always returns 1d array, if file has 2 channels, only the first one gets returned here
    Also returns sample-rate
    #TODO: add parameter for setting which channel we want to import, maybe we could even 'merge' the channels at some point?
    """
    audio, sample_rate = sf.read(path, always_2d=True)
    samples = audio[:, 0]
    print(
        f"Imported Audio-File {os.path.basename(path)} - Total Samples: {len(samples)} - Sample-Rate: {sample_rate}"
    )
    return samples, sample_rate


def export_signal_as_audio_file(signal, sample_rate, name):
    sf.write("./data/output/" + name + ".wav", signal, sample_rate, subtype="PCM_16")
    print(
        f'Exported Signal to file "{name}.wav" \nTotal Samples: {len(signal)} with Sample-Rate: {sample_rate}'
    )
