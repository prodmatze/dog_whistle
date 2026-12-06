import pytest
import numpy as np
import soundfile as sf

from encoder.bfsk import Encoder
from reciever import decode_audio_file

# GLOBALS
SAMPLE_RATE = 48000  # sample-rate
AMPLITUDE = 0.1  # max amplitude

SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
SYMBOL_DURATION = 0.1
PADDING_LENGTH = 1800

message = "01001101011100101101"

encoder = Encoder(SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS, AMPLITUDE, "pipewire")


def test_file_round_trip(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder.encode_with_phase_carry(message)

    sf.write(path, encoded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = decode_audio_file(path, 0, len(message), SYMBOLS, SYMBOL_DURATION)

    assert decoded_message == message


def test_file_round_trip_with_padding(tmp_path):
    path = tmp_path / "message.wav"
    encoded_signal = encoder.encode_with_phase_carry(message)

    silence = np.zeros(PADDING_LENGTH)
    padded_signal = np.concatenate((silence, encoded_signal, silence))
    sf.write(path, padded_signal, SAMPLE_RATE, subtype="PCM_16")

    decoded_message = decode_audio_file(
        path, PADDING_LENGTH, len(message), SYMBOLS, SYMBOL_DURATION
    )
    assert decoded_message == message
