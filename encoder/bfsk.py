import numpy as np
import sounddevice as sd


class Encoder:
    def __init__(self, sample_rate, symbol_duration, symbols, amplitude, device):
        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols
        self.amplitude = amplitude
        self.device = device

    def encode(self, message):
        samples_per_symbol = self.sample_rate * self.symbol_duration

        n = np.arange(samples_per_symbol)
        time_s = n / self.sample_rate

        symbol_sample_collection = []
        for symbol in message:
            if symbol == "0":
                symbol_samples = self.amplitude * np.sin(
                    2 * np.pi * self.symbols["0"] * time_s
                )
            else:
                symbol_samples = self.amplitude * np.sin(
                    2 * np.pi * self.symbols["1"] * time_s
                )

            symbol_sample_collection.append(symbol_samples)

        samples = np.concatenate(symbol_sample_collection)

        return samples

    def play_samples_array(self, samples_array):
        sd.play(data=samples_array, samplerate=self.sample_rate, device=self.device)
        sd.wait()
