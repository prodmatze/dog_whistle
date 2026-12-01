import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt

from encoder.bfsk import Encoder


# GLOBALS
SR = 48000  # sample-rate

playback_time = 1  # playback-time in seconds
frequency_hz = 1000  # constant hz to play
amplitude = 0.1  # max amplitude

symbols = {"0": 655, "1": 1200}  # frequencies in hz for each symbol
symbol_duration = 0.05
message = "01100101011001110101010"


def generate_samples_array(sample_rate, playback_time, frequency_hz, amplitude):
    total_samples = round(sample_rate * playback_time)
    n = np.arange(total_samples)
    time_s = n / sample_rate

    samples_array = amplitude * np.sin(2 * np.pi * frequency_hz * time_s)
    return samples_array


def play_samples_array(samples_array):
    sd.play(data=samples_array, samplerate=SR, device="pipewire")
    sd.wait()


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


signal_encoder = Encoder(
    sample_rate=SR,
    symbol_duration=symbol_duration,
    symbols=symbols,
    amplitude=amplitude,
    device="pipewire",
)

if __name__ == "__main__":
    ### phase resets to 0 after every symbol boundary
    # signal = signal_encoder.encode(message)
    # signal_encoder.play_samples_array(signal)
    # plot_samples_array(signal, SR)

    ### where phase gets carried over from previous symbol
    signal_phase = signal_encoder.encode_with_phase_carry(message)
    signal_encoder.play_samples_array(signal_phase)
    plot_samples_array(signal_phase, SR)
