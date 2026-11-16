import numpy as np
import sounddevice as sd
import soundfile as sf

from encoder import Encoder


# GLOBALS
SR = 48000  # sample-rate

playback_time = 1  # playback-time in seconds
frequency_hz = 1000  # constant hz to play
amplitude = 0.1  # max amplitude

symbols = {"0": 200, "1": 2000}
symbol_duration = 0.2
message = "011010100011111101010101"


def generate_samples_array(sample_rate, playback_time, frequency_hz, amplitude):
    total_samples = round(sample_rate * playback_time)
    n = np.arange(total_samples)
    time_s = n / sample_rate

    samples_array = amplitude * np.sin(2 * np.pi * frequency_hz * time_s)
    return samples_array


def play_samples_array(samples_array):
    sd.play(data=samples_array, samplerate=SR, device="SoundCore 2")
    sd.wait()


signal_encoder = Encoder(
    sample_rate=SR,
    symbol_duration=symbol_duration,
    symbols=symbols,
    amplitude=amplitude,
)

if __name__ == "__main__":
    signal = signal_encoder.encode(message)
    play_samples_array(signal)
