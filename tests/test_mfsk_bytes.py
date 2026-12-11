import pytest

from decoder.mfsk import Decoder
from encoder.mfsk import Encoder
from serialization import bits_to_bytes, bytes_to_bits

SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1
AMPLITUDE = 0.1
SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
PREAMBLE_FULL = "00100111"
PREAMBLE_SMALL = "00"
PREAMBLE_MALFORMED = "00xD"


@pytest.mark.parametrize(
    "payload, expected_samples",
    [
        (bytes([0x1B, 0xE4]), 38400),
        (bytes([0x00, 0x00, 0xFF]), 57600),
    ],
    ids=["all-pairs-in-different-orders", "leading-zeros-and-repeated-pairs"],
)
def test_clean_mfsk_byte_round_trip(payload, expected_samples):
    """
    recover exact bytes through the clean, in-memory path
    """
    encoder = Encoder(
        sample_rate=SAMPLE_RATE,
        symbol_duration=SYMBOL_DURATION,
        symbols=SYMBOLS,
        amplitude=AMPLITUDE,
        device=None,
    )
    decoder = Decoder(
        sample_rate=SAMPLE_RATE,
        symbol_duration=SYMBOL_DURATION,
        symbols=SYMBOLS,
    )

    transmitted_bits = bytes_to_bits(payload)
    signal = encoder.encode_with_phase_carry(transmitted_bits)

    # 4 two-bit symbols per byte, each containing 4800 samples.
    assert len(signal) == expected_samples

    recovered_bits = decoder.decode_signal(signal)
    recovered_payload = bits_to_bytes(recovered_bits)

    assert recovered_payload == payload, (
        f"sent {payload.hex()}, recovered {recovered_payload.hex()}"
    )


@pytest.mark.parametrize(
    "payload, preamble, expected_samples",
    [
        (bytes([0x1B, 0xE4]), PREAMBLE_FULL, 57600),
        (bytes([0x1B, 0xE4]), PREAMBLE_SMALL, 43200),
    ],
    ids=["four-symbol-preamble", "one-symbol-preamble"],
)
def test_clean_mfsk_byte_round_trip_with_preamble(
    payload, preamble, expected_samples
):
    """
    recover the complete frame, then separate the preamble from the payload
    """
    encoder = Encoder(
        sample_rate=SAMPLE_RATE,
        symbol_duration=SYMBOL_DURATION,
        symbols=SYMBOLS,
        amplitude=AMPLITUDE,
        device=None,
        preamble=preamble,
    )
    decoder = Decoder(
        sample_rate=SAMPLE_RATE,
        symbol_duration=SYMBOL_DURATION,
        symbols=SYMBOLS,
    )

    transmitted_bits = bytes_to_bits(payload)
    signal = encoder.encode_with_phase_carry(transmitted_bits)

    # Eight payload symbols plus four or one preamble symbols, at 4800 samples each.
    assert len(signal) == expected_samples

    recovered_frame_bits = decoder.decode_signal(signal)
    assert recovered_frame_bits == preamble + transmitted_bits

    # A preamble need not contain whole bytes; remove it before byte conversion.
    recovered_payload_bits = recovered_frame_bits[len(preamble) :]
    recovered_payload = bits_to_bytes(recovered_payload_bits)

    assert recovered_payload == payload, (
        f"sent {payload.hex()}, recovered {recovered_payload.hex()}"
    )


@pytest.mark.parametrize(
    "preamble",
    [PREAMBLE_MALFORMED, "0"],
    ids=["nonbinary-preamble", "incomplete-symbol-preamble"],
)
def test_mfsk_encoder_rejects_malformed_preamble(preamble):
    with pytest.raises(ValueError):
        Encoder(
            sample_rate=SAMPLE_RATE,
            symbol_duration=SYMBOL_DURATION,
            symbols=SYMBOLS,
            amplitude=AMPLITUDE,
            device=None,
            preamble=preamble,
        )
