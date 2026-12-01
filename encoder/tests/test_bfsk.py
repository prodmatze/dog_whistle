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

test_bfsk_encoder_with_phase = Encoder(
    sample_rate=48000,
    symbol_duration=0.0005,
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


def test_sample_values_0():
    """
    test specific samples against known values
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


def test_sample_values_1():
    """
    test specific samples against known values
    calculations:
    n = np.arange(sample_rate)
    sample_values[n] = ampl * sin(n * 2pi*freq/sample_rate)
    samples per cycle = 48000/1200 = 40
    quarter cycle = 40/4 = 10
    every 10 samples -> quarter turn

    sample indicies we test: [0, 10, 20, 30, 40]
    """
    sample_array = test_bfsk_encoder.encode("1")

    assert sample_array[0] == 0
    assert sample_array[10] == pytest.approx(test_bfsk_encoder.amplitude * 1)
    assert sample_array[20] == pytest.approx(test_bfsk_encoder.amplitude * 0)
    assert sample_array[30] == pytest.approx(test_bfsk_encoder.amplitude * -1)
    assert sample_array[40] == pytest.approx(test_bfsk_encoder.amplitude * 0)


def test_sample_values_01():
    """
    test specific samples against known values
    calculations:
    n = np.arange(sample_rate*symbol_duration)
    sample_values_0[n] = ampl * sin(n * 2pi*symbols['0']/sample_rate)
    sample_values_1[n+sample_rate*symbol_duration] = ampl * sin(n * 2pi*symbols['1']/sample_rate)
    samples per cycle for 0 = 48000/500 = 96
    samples per cycle for 1 = 48000/1200 = 40

    quarter cycle for 0 = 96/4 = 24
    every 24 samples -> quarter turn
    quarter cycle for 1 = 40/4 = 10
    every 10 samples -> quarter turn

    sample indicies we test: [0, 24, 48, 72, 96, 4800, 4810, 4820, 4830, 4840]
    """
    sample_array = test_bfsk_encoder.encode("01")

    assert sample_array[0] == 0
    assert sample_array[24] == pytest.approx(test_bfsk_encoder.amplitude * 1)
    assert sample_array[48] == pytest.approx(test_bfsk_encoder.amplitude * 0)
    assert sample_array[72] == pytest.approx(test_bfsk_encoder.amplitude * -1)
    assert sample_array[96] == pytest.approx(test_bfsk_encoder.amplitude * 0)
    assert sample_array[4800] == 0
    assert sample_array[4810] == pytest.approx(test_bfsk_encoder.amplitude * 1)
    assert sample_array[4820] == pytest.approx(test_bfsk_encoder.amplitude * 0)
    assert sample_array[4830] == pytest.approx(test_bfsk_encoder.amplitude * -1)
    assert sample_array[4840] == pytest.approx(test_bfsk_encoder.amplitude * 0)


def test_carry__vs_reset_phase_method():
    """
    test wether the phase gets carried over correctly accross symbol boundries
    also
    test the same parameters against the old method where phase just gets reset between symbols
    """
    sample_array_with_carried_phase = (
        test_bfsk_encoder_with_phase.encode_with_phase_carry("01")
    )
    sample_array_with_reset_phase = test_bfsk_encoder_with_phase.encode("01")

    assert sample_array_with_carried_phase[24] == pytest.approx(0.5)
    assert sample_array_with_carried_phase[34] == pytest.approx(0)
    assert sample_array_with_carried_phase[44] == pytest.approx(-0.5)
    assert sample_array_with_reset_phase[24] == pytest.approx(0)
    assert sample_array_with_reset_phase[34] == pytest.approx(0.5)
    assert sample_array_with_reset_phase[44] == pytest.approx(0)
