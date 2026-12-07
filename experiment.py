from encoder.bfsk import Encoder
from decoder.bfsk import Decoder

# GLOBALS
SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.1  # in seconds
AMPLITUDE = 0.5
SYMBOLS = {"0": 500, "1": 1200}  # frequencies in hz for each symbol

DEVICE = None  # Encoder only; no playback

MESSAGE = "00"


encoder = Encoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
    amplitude=AMPLITUDE,
    device="pipewire",
)

decoder = Decoder(
    sample_rate=SAMPLE_RATE,
    symbol_duration=SYMBOL_DURATION,
    symbols=SYMBOLS,
)

if __name__ == "__main__":
    signal = encoder.encode_with_phase_carry(MESSAGE)

    baseline_chunk = signal[:4800]
    shifted_chunk = signal[12:4812]
    print(
        f"{'Bit':>3} {'Hz':>5} {'Sine (S)':>12} {'Cosine (C)':>12} "
        f"{'Bin':>3} {'z.real':>12} {'z.imag':>12} "
        f"{'S^2+C^2':>12} {'abs(z)**2':>12} {'|diff|':>10}"
    )
    print("baseline")
    decoded_chunk = decoder.quadrature_correlation(baseline_chunk)
    print("shift +12 samples")
    decoded_chunk_shifted = decoder.quadrature_correlation(shifted_chunk)
