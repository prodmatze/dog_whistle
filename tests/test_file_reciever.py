import pytest
import numpy as np
import soundfile as sf

from encoder.bfsk import Encoder
import reciever

# GLOBALS
SAMPLE_RATE = 48000
AMPLITUDE = 0.1

SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
SYMBOL_DURATION = 0.1
PADDING_LENGTH = 1800  # number of zero-samples to put at the start and/or end of encoded signal, for testing recievers decode_audio_file function

MESSAGE = "01001101011100101101"

encoder = Encoder(SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS, AMPLITUDE, "pipewire")


def test_file_round_trip(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder.encode_with_phase_carry(MESSAGE)

    sf.write(path, encoded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = reciever.decode_audio_file(
        path, 0, len(MESSAGE), SYMBOLS, SYMBOL_DURATION
    )

    assert decoded_message == MESSAGE


def test_file_round_trip_with_padding(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder.encode_with_phase_carry(MESSAGE)

    silence = np.zeros(PADDING_LENGTH)
    padded_signal = np.concatenate((silence, encoded_signal, silence))
    sf.write(path, padded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = reciever.decode_audio_file(
        path, PADDING_LENGTH, len(MESSAGE), SYMBOLS, SYMBOL_DURATION
    )
    assert decoded_message == MESSAGE
