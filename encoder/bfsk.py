import numpy as np
import sounddevice as sd
import soundfile as sf
import time

from utils import validate_and_return_symbol_length


class Encoder:
    def __init__(self, sample_rate, symbol_duration, symbols, amplitude, device):
        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols
        self.amplitude = amplitude
        self.device = device

        self.samples_per_symbol = validate_and_return_symbol_length(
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

        delta_theta_0 = 2 * np.pi * (self.symbols["0"] / self.sample_rate)
        delta_theta_1 = 2 * np.pi * (self.symbols["1"] / self.sample_rate)
        phi = 0

        n = np.arange(self.samples_per_symbol)

        symbol_sample_collection = []
        for symbol in message:
            if symbol == "0":
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_0 * n)
                new_phi = phi + delta_theta_0 * (len(symbol_samples))
            else:
                symbol_samples = self.amplitude * np.sin(phi + delta_theta_1 * n)
                new_phi = phi + delta_theta_1 * (len(symbol_samples))

            phi = new_phi
            symbol_sample_collection.append(symbol_samples)

        samples = np.concatenate(symbol_sample_collection)

        return samples

    def export_signal_as_audio_file(self, signal, sample_rate, name):
        sf.write(name + ".wav", signal, sample_rate, subtype="PCM_16")
        print(
            f'Exported Signal to file "{name}.wav" \nTotal Samples: {len(signal)} with Sample-Rate: {sample_rate}'
        )

    def play_samples_array(self, samples_array):
        sd.play(data=samples_array, samplerate=self.sample_rate, device=self.device)
        sd.wait()
