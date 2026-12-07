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
        "./data/input/padded_signal_1800_pad_samples.wav", 1800, 20, SYMBOLS, 0.1
    )
    print(decoded_signal)
    if decoded_signal == MESSAGE:
        print("DECODED CORRECTLY!")
