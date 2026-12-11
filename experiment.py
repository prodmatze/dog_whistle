from encoder.bfsk import Encoder as BFSKEncoder
from decoder.bfsk import Decoder as BFSKDecoder

from encoder.mfsk import Encoder as MFSKEncoder
from decoder.mfsk import Decoder as MFSKDecoder

import serialization
import utils
import reciever

# GLOBALS
SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1  # in seconds
AMPLITUDE = 0.5
BFSK_SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
MFSK_SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
DEVICE = None  # Encoder only; no playback

MESSAGE = "00"

MESSAGE_BYTES = bytes([0x1B, 0xE4])

encoder_bfsk = BFSKEncoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=BFSK_SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder_bfsk = BFSKDecoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=BFSK_SYMBOLS,
)

encoder_mfsk = MFSKEncoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=MFSK_SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder_mfsk = MFSKDecoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=MFSK_SYMBOLS,
)
if __name__ == "__main__":
    payload_bits = serialization.bytes_to_bits(MESSAGE_BYTES)
    print(f"payload bits: {payload_bits}")
    signal = encoder_mfsk.encode_with_phase_carry(payload_bits)
    print(f"signal length: {len(signal)}")

    utils.export_signal_as_audio_file(signal, SAMPLE_RATE, "mfsk_test_01")

    decoded_signal_bytes = reciever.decode_audio_file_mfsk(
        "./data/output/mfsk_test_01.wav", 0, 8, MFSK_SYMBOLS, SYMBOL_DURATION
    )

    print(f"decoded bytes: {decoded_signal_bytes}")


# if __name__ == "__main__":
#     signal = encoder_bfsk.encode_with_phase_carry(MESSAGE)
#
#     baseline_chunk = signal[:4800]
#     shifted_chunk = signal[12:4812]
#     print(
#         f"{'Bit':>3} {'Hz':>5} {'Sine (S)':>12} {'Cosine (C)':>12} "
#         f"{'Bin':>3} {'z.real':>12} {'z.imag':>12} "
#         f"{'S^2+C^2':>12} {'abs(z)**2':>12} {'|diff|':>10}"
#     )
#     print("baseline")
#     decoded_chunk = decoder_bfsk.quadrature_correlation(baseline_chunk)
#     print("shift +12 samples")
#     decoded_chunk_shifted = decoder_bfsk.quadrature_correlation(shifted_chunk)
