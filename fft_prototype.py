from re import M
from encoder.mfsk import Encoder
from decoder.mfsk import Decoder

import reciever
import utils
import serialization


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

#'random' 8bit preamble for declaring and finding transmission-start
PREAMBLE = "00100111"

original_text = "hello"


encoder = Encoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
    preamble=PREAMBLE,
)

decoder = Decoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
)

if __name__ == "__main__":
    print(f"Original message: {original_text}")

    payload_bytes = original_text.encode("utf-8")
    print(f"Text-Payload Bytes: {payload_bytes}")

    payload_bits = serialization.bytes_to_bits(payload_bytes)
    print(f"Text-Payload Bits: {payload_bits}")

    signal = encoder.encode_with_phase_carry(payload_bits)
    print(f"Encoded Payload: {len(signal)} samples...")

    recieved_bits = decoder.decode_signal(signal)
    print(f"Recieved Bits from Decoder: {recieved_bits}")

    recieved_payload = serialization.bits_to_bytes(recieved_bits)
    print(f"Recieved Bits converted to Bytes: {recieved_payload}")
    recieved_text = recieved_payload.decode("utf-8")
    print(f"Decoded Bytes to Text: {recieved_text}")
