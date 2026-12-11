import numpy as np
import pytest

from decoder.mfsk import Decoder
from encoder.mfsk import Encoder
from fft_prototype import SYMBOLS

SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1
AMPLITUDE = 0.1


@pytest.mark.parametrize(
    "frequency, error",
    [(505, "does not fall on an fft bin"), (24000, "below 24000")],
    ids=["off-bin", "at-nyquist"],
)
def test_decoder_rejects_unsupported_symbol_frequencies(frequency, error):
    symbols = {**SYMBOLS, "00": frequency}

    with pytest.raises(ValueError, match=error):
        Decoder(SAMPLE_RATE, SYMBOL_DURATION, symbols)


@pytest.mark.parametrize(
    "frequency, expected_symbol",
    [(500, "00"), (1200, "01"), (1900, "10"), (2600, "11")],
    ids=["500Hz-00", "1200Hz-01", "1900Hz-10", "2600Hz-11"],
)
@pytest.mark.parametrize("phase", [0.0, np.pi / 4], ids=["zero-phase", "pi-over-4"])
def test_each_tone_returns_its_label_and_matching_score(
    frequency, expected_symbol, phase
):
    """
    the decorators tells the test to run multiple times, each with defined frequency, expected_symbol, and phase as parameters:
    2 different phases(0 and pi/4), each with 4 different frequencies(+ their expected symbols) = 8 tests total
    """
    decoder = Decoder(SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS)

    # generate tones here, makes sure potential decoder errors dont mess with test results
    n = np.arange(4800)
    chunk = AMPLITUDE * np.sin(2 * np.pi * frequency * n / SAMPLE_RATE + phase)

    winner, scores = decoder.fft_on_symbol_chunk(chunk)

    assert winner == expected_symbol
    assert set(scores) == {"00", "01", "10", "11"}
    # for an on-bin tone: (A * N / 2) ** 2 = (0.1 * 4800 / 2) ** 2.
    # A = amplitude
    # N = nr of samples
    assert scores[expected_symbol] == pytest.approx(57600)

    """
    Explanation: 
    Across these whole-cycle windows, the average of those (sin^2) values is (1/2). Adding all (N) products therefore gives (AN/2). The matching cosine correlation is zero at this phase.

    Changing the starting phase redistributes the result between the sine and cosine correlations, but their combined magnitude stays (AN/2). NumPy’s default forward FFT leaves these sums unscaled—it does not divide them by (N). [Normalization documentation](https://github.com/numpy/numpy/blob/v2.5.4/doc/neps/release/1.20.0-notes.md)
    """


def test_shorter_symbol_uses_the_correct_bin_and_score():
    """
    test 0.05s duration, affects bin-number and score
    """
    decoder = Decoder(SAMPLE_RATE, 0.05, SYMBOLS)
    n = np.arange(2400)
    chunk = AMPLITUDE * np.sin(2 * np.pi * 500 * n / SAMPLE_RATE)

    winner, scores = decoder.fft_on_symbol_chunk(chunk)

    # 500 hz occupies bin 25 in this window -> bin nrs are determined by window-size(time interval)!
    assert winner == "00"
    assert scores["00"] == pytest.approx(14400)


def test_silence_returns_no_winner_and_stops_message_decoding():
    decoder = Decoder(SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS)
    silence = np.zeros(4800)

    winner, scores = decoder.fft_on_symbol_chunk(silence)

    assert winner is None
    assert scores == pytest.approx({"00": 0.0, "01": 0.0, "10": 0.0, "11": 0.0})
    with pytest.raises(ValueError, match="scores are zero"):
        decoder.decode_signal(silence)


def test_encoder_rejects_invalid_message_characters():
    encoder = Encoder(
        sample_rate=SAMPLE_RATE,
        symbol_duration=SYMBOL_DURATION,
        symbols=SYMBOLS,
        amplitude=AMPLITUDE,
        device=None,
    )

    # complete pairs ensure this fails for the invalid character, not message length.
    with pytest.raises(ValueError, match="invalid char"):
        encoder.encode_with_phase_carry("000x11")
