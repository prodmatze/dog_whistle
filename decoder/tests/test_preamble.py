import numpy as np
import pytest

from decoder.mfsk import Decoder
from serialization import bits_to_bytes

SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1
SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
PREAMBLE = "00100111"
PREAMBLE_SAMPLES = 19200


def make_preamble_case():
    decoder = Decoder(
        SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS, preamble=PREAMBLE
    )
    # Independently specify the preamble followed by the two-byte payload 1b e4.
    frequencies = [500, 1900, 1200, 2600, 500, 1200, 1900, 2600,
                   2600, 1900, 1200, 500]
    n = np.arange(4800)
    frame = np.concatenate([
        0.1 * np.sin(2 * np.pi * frequency * n / SAMPLE_RATE)
        for frequency in frequencies
    ])
    return decoder, frame


def test_preamble_score_distinguishes_correct_and_half_symbol_alignment():
    decoder, frame = make_preamble_case()
    recording = np.concatenate((np.zeros(1237), frame))

    start, aligned_score = decoder.score_preamble_at_s(recording, 1237)
    _, shifted_score = decoder.score_preamble_at_s(recording, 3637)

    assert start == 1237
    assert aligned_score == pytest.approx(1.0)
    assert shifted_score == pytest.approx(0.5)


def test_coarse_search_can_be_refined_to_recover_payload():
    decoder, frame = make_preamble_case()
    recording = np.concatenate((np.zeros(1237), frame))

    coarse_start, coarse_score = decoder.find_preamble(recording, step_size=48)
    assert coarse_start is not None
    assert coarse_start % 48 == 0
    assert abs(coarse_start - 1237) < 48
    assert coarse_score > 0.99

    start, score = decoder.find_preamble(
        recording, step_size=1,
        start_sample=coarse_start - 48, last_sample=coarse_start + 48,
    )
    assert start == 1237
    assert score == pytest.approx(1.0)

    payload_start = start + PREAMBLE_SAMPLES
    payload_bits = decoder.decode_signal(recording[payload_start:payload_start + 38400])
    assert bits_to_bytes(payload_bits) == bytes([0x1B, 0xE4])


@pytest.mark.parametrize("last_sample", [None, 100000], ids=["default", "clamped"])
def test_search_includes_the_last_complete_preamble(last_sample):
    decoder, frame = make_preamble_case()
    recording = np.concatenate((np.zeros(48), frame[:PREAMBLE_SAMPLES]))

    start, score = decoder.find_preamble(recording, 48, last_sample=last_sample)

    assert start == 48
    assert score == pytest.approx(1.0)


@pytest.mark.parametrize("last_sample", [None, 0], ids=["default", "explicit-zero"])
def test_recording_exactly_one_preamble_long_checks_sample_zero(last_sample):
    decoder, frame = make_preamble_case()

    start, score = decoder.find_preamble(
        frame[:PREAMBLE_SAMPLES], 48, last_sample=last_sample
    )

    assert start == 0
    assert score == pytest.approx(1.0)


def test_last_sample_is_an_inclusive_candidate_start_limit():
    decoder, frame = make_preamble_case()
    recording = np.concatenate((np.zeros(48), frame[:PREAMBLE_SAMPLES]))

    excluded_start, _ = decoder.find_preamble(recording, 48, last_sample=47)
    included_start, _ = decoder.find_preamble(recording, 48, last_sample=48)

    assert excluded_start == 0
    assert included_start == 48


@pytest.mark.parametrize(
    "sample_count, last_sample",
    [(19199, None), (19200, -1)],
    ids=["recording-too-short", "empty-search-range"],
)
def test_search_with_no_complete_candidates_returns_none(sample_count, last_sample):
    decoder, frame = make_preamble_case()

    assert decoder.find_preamble(
        frame[:sample_count], 48, last_sample=last_sample
    ) == (None, 0.0)


def test_silence_returns_no_positive_scoring_candidate():
    decoder, _ = make_preamble_case()

    assert decoder.find_preamble(np.zeros(PREAMBLE_SAMPLES), 48) == (None, 0.0)


def test_scoring_and_search_require_a_nonempty_preamble():
    _, frame = make_preamble_case()
    decoder = Decoder(SAMPLE_RATE, SYMBOL_DURATION, SYMBOLS)

    with pytest.raises(ValueError):
        decoder.score_preamble_at_s(frame, 0)
    with pytest.raises(ValueError):
        decoder.find_preamble(frame, 48)


@pytest.mark.parametrize("step_size", [0, -48])
def test_search_rejects_nonpositive_steps(step_size):
    decoder, frame = make_preamble_case()

    with pytest.raises(ValueError):
        decoder.find_preamble(frame, step_size)


@pytest.mark.parametrize("start_sample", [-1, 1])
def test_scorer_requires_a_complete_interval_inside_the_recording(start_sample):
    decoder, frame = make_preamble_case()

    with pytest.raises(ValueError):
        decoder.score_preamble_at_s(frame[:PREAMBLE_SAMPLES], start_sample)
