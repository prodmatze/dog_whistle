import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt

from encoder.bfsk import Encoder
from decoder.bfsk import Decoder

from utils import validate_and_return_symbol_length


# GLOBALS
SR = 48000  # sample-rate

playback_time = 1  # playback-time in seconds
frequency_hz = 1000  # constant hz to play
amplitude = 0.1  # max amplitude

symbols = {"0": 655, "1": 1200}  # frequencies in hz for each symbol
symbol_duration = 0.05
message = "01001110101010101"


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


encoder = Encoder(
    sample_rate=SR,
    symbol_duration=symbol_duration,
    symbols=symbols,
    amplitude=amplitude,
    device="pipewire",
)

decoder = Decoder(
    sample_rate=SR,
    symbol_duration=symbol_duration,
    symbols=symbols,
    amplitude=amplitude,
)

if __name__ == "__main__":
    ### phase resets to 0 after every symbol boundary
    # signal = signal_encoder.encode(message)
    # signal_encoder.play_samples_array(signal)
    # plot_samples_array(signal, SR)

    ### where phase gets carried over from previous symbol
    print(f"Original Message: {message}")
    signal = encoder.encode_with_phase_carry(message)
    print(f"Encoded Signal: {signal}")
    encoder.play_samples_array(signal)

    decoded_message = decoder.decode_signal(signal)
    print(f"decoded message: {decoded_message}")
    if decoded_message == message:
        print("MESSAGE DECODED 100% CORRECT!")

    plot_samples_array(signal, SR)
