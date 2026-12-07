from re import M
from encoder.mfsk import Encoder
from decoder.mfsk import Decoder

import reciever
import utils


# GLOBALS
SAMPLE_RATE = 48000
AMPLITUDE = 0.1

SYMBOLS = {
    "00": 500,
    "01": 1200,
    "10": 1900,
    "11": 2600,
}  # frequencies in hz for each symbol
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
    print(f"Original Message: {MESSAGE}")
    encoded_signal = encoder.encode_with_phase_carry(MESSAGE)

    decoded_signal = decoder.decode_signal(encoded_signal)
    print(f"Decoded Message: {decoded_signal}")

    if decoded_signal == MESSAGE:
        print("SUCCESS!")
