import numpy as np
import sounddevice as sd

from utils import validate_and_return_symbol_length


def generate_reference_arrays(symbols, sample_rate, samples_per_symbol, amplitude):
    delta_theta_0 = 2 * np.pi * (symbols["0"] / sample_rate)
    delta_theta_1 = 2 * np.pi * (symbols["1"] / sample_rate)

    n = np.arange(samples_per_symbol)

    samples_0 = amplitude * np.sin(delta_theta_0 * n)
    samples_1 = amplitude * np.sin(delta_theta_1 * n)

    return {"reference_0": samples_0, "reference_1": samples_1}


class Decoder:
    def __init__(self, sample_rate, symbol_duration, symbols, amplitude=1.0):
        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols
        self.amplitude = amplitude

        self.samples_per_symbol = validate_and_return_symbol_length(
            self.sample_rate, self.symbol_duration
        )

        self.reference_tones = generate_reference_arrays(
            self.symbols, self.sample_rate, self.samples_per_symbol, self.amplitude
        )

    def slice_signal(self, signal):
        # TODO: later, when short/incomplete symbol-chunks at the end, slice the reference tones to match the short symbol and then compare
        # TODO: can be done via reference[:len(chunk)]
        # for now, lets just reject incomplete symbol chunks
        if len(signal) % self.samples_per_symbol != 0:
            raise ValueError("Signal ends with an incomplete symbol")

        signal_chunks = []

        for i in range(0, len(signal), self.samples_per_symbol):
            signal_chunks.append(signal[i : i + self.samples_per_symbol])
            # slicing stops at the arrays end, without raising error or adding padding
            # so if signal is 250 long for example, signal[200:300] results in a length of 50
            # very nice feature if you ask me...

        return signal_chunks

    def compare_symbol_to_reference(self, symbol, reference):
        result = None
        return result
