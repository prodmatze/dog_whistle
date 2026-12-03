import numpy as np
import sounddevice as sd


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

        self.samples_per_symbol = int(self.sample_rate * self.symbol_duration)

        self.reference_tones = generate_reference_arrays(
            self.symbols, self.sample_rate, self.samples_per_symbol, self.amplitude
        )

    def slice_signal(self, signal):

        signal_chunks = []

        for i in range(0, len(signal), self.samples_per_symbol):
            signal_chunks.append(signal[i : i + self.samples_per_symbol])

        return signal_chunks

    def compare_symbol_to_reference(self, symbol, reference):
        result = None
        return result
