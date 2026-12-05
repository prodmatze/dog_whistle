import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt

from encoder.bfsk import Encoder
from decoder.bfsk import Decoder

from utils import (
    validate_and_return_symbol_length,
    import_signal_from_audio_file,
    export_signal_as_audio_file,
)


# GLOBALS
SR = 48000  # sample-rate

playback_time = 1  # playback-time in seconds
frequency_hz = 1000  # constant hz to play
amplitude = 0.1  # max amplitude

symbols = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
symbol_duration = 0.1
message = "01001101011100101101"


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
)


if __name__ == "__main__":
    imported_signal, imported_signal_sample_rate = import_signal_from_audio_file(
        "./data/input/test_signal_1_output.wav"
    )
    imported_audio_decoder = Decoder(
        sample_rate=imported_signal_sample_rate,
        symbol_duration=symbol_duration,
        symbols=symbols,
    )

    decoded_message = imported_audio_decoder.decode_signal(imported_signal)
    print(decoded_message)
    encoder.play_samples_array(imported_signal)

# if __name__ == "__main__":
#     print(f"Original Message: {message}")
#
#     signal = encoder.encode_with_phase_carry(message)
#     print(f"Encoded Signal: {signal}")
#     export_signal_as_audio_file(signal, SR, "test_signal_1")
#
#     imported_signal, imported_signal_sample_rate = import_signal_from_audio_file(
#         "./data/input/test_signal_1_output.wav"
#     )
#
#     encoder.play_samples_array(signal)
#
#     decoded_message = decoder.decode_signal(signal)
#     print(f"decoded message: {decoded_message}")
#
#     if decoded_message == message:
#         print("MESSAGE DECODED 100% CORRECT!")
#
#     plot_samples_array(signal, SR)
