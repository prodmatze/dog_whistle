import numpy as np
import soundfile as sf

from encoder.bfsk import Encoder as BFSKEncoder
from encoder.mfsk import Encoder as MFSKEncoder
import reciever
import serialization

# GLOBALS
SAMPLE_RATE = 48000
AMPLITUDE = 0.1

BFSK_SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
MFSK_SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
SYMBOL_DURATION = 0.1
PADDING_LENGTH = 1800  # number of zero-samples to put at the start and/or end of encoded signal, for testing recievers decode_audio_file function

MESSAGE = "01001101011100101101"
MESSAGE_BYTES = bytes([0x1B, 0xE4])

encoder_bfsk = BFSKEncoder(SAMPLE_RATE, SYMBOL_DURATION, BFSK_SYMBOLS, AMPLITUDE, None)
encoder_mfsk = MFSKEncoder(SAMPLE_RATE, SYMBOL_DURATION, MFSK_SYMBOLS, AMPLITUDE, None)


def test_file_round_trip_bfsk(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder_bfsk.encode_with_phase_carry(MESSAGE)

    sf.write(path, encoded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = reciever.decode_audio_file(
        path, 0, len(MESSAGE), BFSK_SYMBOLS, SYMBOL_DURATION
    )

    assert decoded_message == MESSAGE


def test_file_round_trip_with_padding_bfsk(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder_bfsk.encode_with_phase_carry(MESSAGE)

    silence = np.zeros(PADDING_LENGTH)
    padded_signal = np.concatenate((silence, encoded_signal, silence))
    sf.write(path, padded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = reciever.decode_audio_file(
        path, PADDING_LENGTH, len(MESSAGE), BFSK_SYMBOLS, SYMBOL_DURATION
    )
    assert decoded_message == MESSAGE


def test_file_round_trip_mfsk(tmp_path):
    path = tmp_path / "mfsk_message.wav"
    payload_bits = serialization.bytes_to_bits(MESSAGE_BYTES)
    encoded_signal = encoder_mfsk.encode_with_phase_carry(payload_bits)

    # Two bytes occupy eight two-bit symbols, each with 4,800 samples.
    assert len(encoded_signal) == 38400
    sf.write(path, encoded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_bytes = reciever.decode_audio_file_mfsk(
        path, 0, 8, MFSK_SYMBOLS, SYMBOL_DURATION
    )

    assert decoded_bytes == MESSAGE_BYTES


def test_file_round_trip_with_padding_mfsk(tmp_path):
    path = tmp_path / "mfsk_message.wav"
    payload_bits = serialization.bytes_to_bits(MESSAGE_BYTES)
    encoded_signal = encoder_mfsk.encode_with_phase_carry(payload_bits)

    leading_silence = np.zeros(PADDING_LENGTH)
    trailing_silence = np.zeros(2400)
    padded_signal = np.concatenate((leading_silence, encoded_signal, trailing_silence))
    sf.write(path, padded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_bytes = reciever.decode_audio_file_mfsk(
        path, PADDING_LENGTH, 8, MFSK_SYMBOLS, SYMBOL_DURATION
    )

    assert decoded_bytes == MESSAGE_BYTES
