from encoder.bfsk import Encoder
from decoder.bfsk import Decoder

import reciever
import utils


# GLOBALS
SAMPLE_RATE = 48000
AMPLITUDE = 0.1

SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
SYMBOL_DURATION = 0.1  # in seconds

MESSAGE = "01001101011100101101"


encoder = Encoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder = Decoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
)

if __name__ == "__main__":
    decoded_signal = reciever.decode_audio_file(
        "./data/input/padded_sigadsfnal_1800_pad_samples.wav", 1800, 20, SYMBOLS, 0.1
    )
    print(decoded_signal)
    if decoded_signal == MESSAGE:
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
