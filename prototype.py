import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt

from encoder.bfsk import Encoder
from decoder.bfsk import Decoder
from reciever import decode_audio_file

from utils import (
    validate_and_return_symbol_length,
    import_signal_from_audio_file,
    export_signal_as_audio_file,
)


# GLOBALS
SR = 48000  # sample-rate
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
    decoded_signal = decode_audio_file(
        "./data/input/padded_signal_1800_pad_samples.wav", 1800, 20, symbols, 0.1
    )
    print(decoded_signal)
    if decoded_signal == message:
        print("DECODED CORRECTLY!")

### generated test audio signal with 1800 zero-samples in the beginning
# if __name__ == "__main__":
#     print(f"message length: {len(message)}")
#     signal = encoder.encode_with_phase_carry(message)
#
#     silence = np.zeros(1800)
#     padded_signal = np.concatenate((silence, signal))
#     export_signal_as_audio_file(padded_signal, SR, "padded_signal_1800_pad_samples")

# if __name__ == "__main__":
#     decoded_signal = decode_audio_file(
#         "./data/input/test_signal_1_output.wav", 0, 20, symbols, 0.1
#     )
#     print(decoded_signal)
