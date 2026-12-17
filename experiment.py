from encoder.bfsk import Encoder as BFSKEncoder
from decoder.bfsk import Decoder as BFSKDecoder

from encoder.mfsk import Encoder as MFSKEncoder
from decoder.mfsk import Decoder as MFSKDecoder

from receiver.streaming import StreamingReceiver

import serialization
import utils
import reciever
import audio_input

# GLOBALS
SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1  # in seconds
AMPLITUDE = 0.5
BFSK_SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol
MFSK_SYMBOLS = {"00": 500, "01": 1200, "10": 1900, "11": 2600}
DEVICE = None  # Encoder only; no playback
PREAMBLE = "00100111"

MESSAGE = "00"

MESSAGE_BYTES = bytes([0x1B, 0xE4])

encoder_bfsk = BFSKEncoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=BFSK_SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder_bfsk = BFSKDecoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=BFSK_SYMBOLS,
)

encoder_mfsk = MFSKEncoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=MFSK_SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder_mfsk = MFSKDecoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=MFSK_SYMBOLS,
    preamble=PREAMBLE,
)

streamer = StreamingReceiver(decoder_mfsk, 100)
if __name__ == "__main__":
    for block, sample_rate in audio_input.stream_audio_file(
        "./data/input/brown_fox_test_recording.wav", block_size=1024, realtime=True
    ):
        streamer.process_block(block)

    # payload_bits = serialization.bytes_to_bits(MESSAGE_BYTES)
    # print(f"payload bits: {payload_bits}")
    # signal = encoder_mfsk.encode_with_phase_carry(payload_bits)
    # print(f"signal length: {len(signal)}")
    #
    # utils.export_signal_as_audio_file(signal, SAMPLE_RATE, "mfsk_test_01")
    #
    # decoded_signal_bytes = reciever.decode_audio_file_mfsk(
    #     "./data/output/mfsk_test_01.wav", 0, 8, MFSK_SYMBOLS, SYMBOL_DURATION
    # )
    #
    # print(f"decoded bytes: {decoded_signal_bytes}")
