import math
import numpy as np
import soundfile as sf
import sounddevice as sd
import os
import matplotlib.pyplot as plt

### PATHS ###
output_dir = "./data/output/"
input_dir = "./data/input/"


### (INPUT-)VALIDATION ###


def validate_symbol_frequencies(symbols, sample_rate, symbol_duration):
    """
    make sure symbol_frequencies are: positive, on-bin, and below half the sample rate. (nyquist frequency)
    return None when valid; otherwise raise ValueError.
    """
    validate_and_return_symbol_length(sample_rate, symbol_duration)

    frequencies = list(symbols.values())
    if not frequencies:
        raise ValueError("Symbol map must contain at least one frequency.")

    are_unique = len(frequencies) == len(set(frequencies))
    if not are_unique:
        raise ValueError("Symbol frequencies must be unique.")

    for frequency in frequencies:
        if not math.isfinite(frequency):
            raise ValueError(f"Symbol frequency must be finite, got: {frequency}.")

        if not 0 < frequency < sample_rate / 2:
            raise ValueError(
                f"Symbol frequency {frequency} hz must be greater than 0 \nand below {sample_rate / 2} hz."
            )

        bin_index = frequency * symbol_duration
        # allow only floating-point roundoff around an integer fft bin
        if not math.isclose(bin_index, round(bin_index), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Symbol frequency {frequency} Hz does not fall on an fft bin \nfor a symbol duration of {symbol_duration} s."
            )


def validate_message(message, bits_per_symbol):
    """
    validate that:
    - message contains ONLY 1s and 0s
    - message contains only whole symbols


    (entire message-building logic will get reworked anyways but...)
    """
    is_valid = True
    for char in message:
        if char != "0" and char != "1":
            is_valid = False
            raise ValueError(f"Message contains invalid char: {char}")
    if (len(message) % bits_per_symbol) != 0:
        is_valid = False
        raise ValueError(
            f"Message must consist of n * {bits_per_symbol} chars - (bits_per_symbol: {bits_per_symbol})"
        )

    return is_valid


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
    if not os.path.isfile(path):
        raise FileNotFoundError
    audio, sample_rate = sf.read(path, always_2d=True)
    samples = audio[:, 0]
    print(
        f"Imported Audio-File {os.path.basename(path)} - Total Samples: {len(samples)} - Sample-Rate: {sample_rate}"
    )
    return samples, sample_rate


def export_signal_as_audio_file(signal, sample_rate, name):
    path = os.path.join(output_dir, f"{name}.wav")
    sf.write(path, signal, sample_rate, subtype="PCM_16")
    print(
        f'Exported Signal to file "{os.path.basename(path)}" \nTotal Samples: {len(signal)} with Sample-Rate: {sample_rate}'
    )


### RE-SAMPLING / SCALING / STRETCHING
def source_positions(input_count, scale, starting_position=None):
    if input_count <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive input length and scale")

    if starting_position is not None:
        remaining = (
            input_count - 1 - starting_position
        )  # remaining distance to last available sample in input array
        output_count = max(
            0, math.floor(remaining * scale) + 1
        )  # determines how many interpolation steps fit in remaining distance,  +1 to include starting position itself
        # scale is ratio of output length to input length, each output sample advances 1/scale input samples... add starting_position to preserve continuity across streaming blocks
        return starting_position + np.arange(output_count) / scale

    output_count = round(input_count * scale)

    return np.arange(output_count) / scale  # source_position = output_index/scale


def scale_signal(signal, scale, starting_position=None):
    """
    scales the signal via linear interpolation between samples
    the 'no starting_position' path is used for scaling in offline-mode
    """
    positions = source_positions(len(signal), scale, starting_position)
    # streaming: interpolate only between available samples
    # future blocks will supply any missing interpolation partners
    if starting_position is not None:
        return np.interp(positions, np.arange(len(signal)), signal)

    # offline: assume silence (0.0) after last sample, this allows interpolation between final recorded sample and zero
    known_positions = np.arange(len(signal) + 1)
    known_values = np.append(signal, 0.0)
    return np.interp(positions, known_positions, known_values)


### PLOTS & CHARTS ###


def plot_samples_array(samples_array, sample_rate):
    time_s = np.arange(len(samples_array)) / sample_rate

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_s, samples_array, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Encoded audio waveform")
    ax.grid(True)
    fig.tight_layout()
    plt.show()


### PLAY AUDIO (mostly for debugging)


def play_samples_array(samples_array, sample_rate, device):
    sd.play(data=samples_array, samplerate=sample_rate, device=device)
    sd.wait()
