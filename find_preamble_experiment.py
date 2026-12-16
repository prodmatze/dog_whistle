from encoder.mfsk import Encoder as MFSKEncoder
from decoder.mfsk import Decoder as MFSKDecoder

import numpy as np
import serialization
import utils
import reciever

# GLOBALS
SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1  # in seconds
AMPLITUDE = 0.5
SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
DEVICE = None  # Encoder only; no playback

MESSAGE_TEXT = "the brown fox jumps over the yellow dog..."
MESSAGE_BYTES = MESSAGE_TEXT.encode("utf-8")
PREAMBLE = "00100111"

BITS_PER_SYMBOL = 2
LEADING_SILENCE_SAMPLES = 1237
SEARCH_STEP_SAMPLES = 48

encoder_mfsk = MFSKEncoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
    preamble=PREAMBLE,
)

decoder_mfsk = MFSKDecoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
    preamble=PREAMBLE,
)
if __name__ == "__main__":
    signal, sample_rate = utils.import_signal_from_audio_file(
        "./data/input/brown_fox_test_recording.wav"
    )
    best_start, best_score = decoder_mfsk.find_preamble(signal, 100)

    print(
        f"best start: {best_start} - best score: {best_score} - sample rate: {sample_rate}"
    )

    estimated_scale = decoder_mfsk.estimate_preamble_scale(signal, best_start)
    signal_sliced_at_preamble = signal[best_start:]
    if estimated_scale is not None:
        rev_scale = 1 / estimated_scale
        scaled_signal = utils.scale_signal(signal_sliced_at_preamble, rev_scale)

    message_start = len(decoder_mfsk.preamble_symbols) * decoder_mfsk.samples_per_symbol
    payload_samples = len(MESSAGE_BYTES) * 8 // BITS_PER_SYMBOL
    message_end = message_start + payload_samples * decoder_mfsk.samples_per_symbol

    payload_signal = scaled_signal[message_start:message_end]

    decoded_signal = decoder_mfsk.decode_signal(payload_signal)
    decoded_bytes = serialization.bits_to_bytes(decoded_signal)
    decoded_msg = decoded_bytes.decode("utf-8")
    print(f"Original Message: {MESSAGE_TEXT}")
    print(f"Decoded Message: {decoded_msg}")
