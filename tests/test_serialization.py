from serialization import bytes_to_bits, bits_to_bytes

payload = bytes([0x1B, 0xE4])
expected_bits = "0001101111100100"


def test_serialization():
    assert bytes_to_bits(payload) == expected_bits
    assert bits_to_bytes(expected_bits) == payload

    assert bytes_to_bits(bytes([0x00, 0xFF])) == "0000000011111111"
    assert bits_to_bytes("0000000011111111") == bytes([0x00, 0xFF])
