import numpy as np
import sounddevice as sd
import soundfile as sf
import time
import utils


class Encoder:
    def __init__(self, sample_rate, symbol_duration, symbols, amplitude, device):
        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols
        self.amplitude = amplitude
        self.device = device

        self.samples_per_symbol = utils.validate_and_return_symbol_length(
            self.sample_rate, self.symbol_duration
        )

    def encode(self, message):
        n = np.arange(self.samples_per_symbol)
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

    def encode_with_phase_carry(self, message):
        if len(message) % 2 != 0:
            raise ValueError("Message must be of even length")

        symbols = []
        for i in range(0, len(message), 2):
            symbols.append(message[i : i + 2])

        print(symbols)
        delta_theta_00 = 2 * np.pi * (self.symbols["00"] / self.sample_rate)
        delta_theta_01 = 2 * np.pi * (self.symbols["01"] / self.sample_rate)
        delta_theta_10 = 2 * np.pi * (self.symbols["10"] / self.sample_rate)
        delta_theta_11 = 2 * np.pi * (self.symbols["11"] / self.sample_rate)
        phi = 0

        n = np.arange(self.samples_per_symbol)

        symbol_sample_collection = []
        for symbol in symbols:
            if symbol == "00":
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_00 * n)
                new_phi = phi + delta_theta_00 * (len(symbol_samples))
                symbol_sample_collection.append(symbol_samples)
                phi = new_phi
            if symbol == "01":
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_01 * n)
                new_phi = phi + delta_theta_01 * (len(symbol_samples))
                symbol_sample_collection.append(symbol_samples)
                phi = new_phi
            if symbol == "10":
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_10 * n)
                new_phi = phi + delta_theta_10 * (len(symbol_samples))
                symbol_sample_collection.append(symbol_samples)
                phi = new_phi
            if symbol == "11":
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_11 * n)
                new_phi = phi + delta_theta_11 * (len(symbol_samples))
                symbol_sample_collection.append(symbol_samples)
                phi = new_phi

        samples = np.concatenate(symbol_sample_collection)

        return samples

    def play_samples_array(self, samples_array):
        sd.play(data=samples_array, samplerate=self.sample_rate, device=self.device)
        sd.wait()
