import pytest
import numpy as np

from encoder.bfsk import Encoder


test_bfsk_encoder = Encoder(
    sample_rate=48000,
    symbol_duration=0.1,
    symbols={"0": 500, "1": 1200},
    amplitude=0.5,
    device="pipewire",
)

test_message = "01"


def test_sample_count():
    sample_array = test_bfsk_encoder.encode(test_message)

    expected_array_length = (
        test_bfsk_encoder.sample_rate
        * test_bfsk_encoder.symbol_duration
        * len(test_message)
    )

    assert len(sample_array) == expected_array_length

    # or: 48000 * 0.2 = 9600
    assert len(sample_array) == 9600


def test_sample_values():
    """
    calculations:
    n = np.arange(sample_rate)
    sample_values[n] = ampl * sin(n * 2pi*freq/sample_rate)

    sample intervals per cycle = 48000/500 = 96
    quarter cycle = 96/4 = 24
    every 24 samples -> quarter turn

    so lets test these sample indicies = [0, 24, 48, 72, 96]
    """
    sample_array = test_bfsk_encoder.encode("0")

    assert sample_array[0] == 0
    assert sample_array[24] == pytest.approx(test_bfsk_encoder.amplitude * 1)
    assert sample_array[48] == pytest.approx(test_bfsk_encoder.amplitude * 0)
    assert sample_array[72] == pytest.approx(test_bfsk_encoder.amplitude * -1)
    assert sample_array[96] == pytest.approx(test_bfsk_encoder.amplitude * 0)
