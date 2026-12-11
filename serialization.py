import utils


def bytes_to_bits(payload: bytes) -> str:
    """
    convert each byte to eight bits, most-significant bit first
    """
    bit_chunks = []

    # formats byte to binary(b) with width 8, filling leading positions with 0s
    for byte in payload:
        bit_chunks.append(f"{byte:08b}")

    return "".join(bit_chunks)


def bits_to_bytes(bits: str) -> bytes:
    """
    reconstruct bytes from complete eight-bit binary groups
    """
    utils.validate_message(bits, bits_per_symbol=8)

    byte_values = []

    for i in range(0, len(bits), 8):
        chunk = bits[i : i + 8]
        byte_values.append(int(chunk, 2))

    return bytes(byte_values)
