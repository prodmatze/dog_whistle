import os
import utils

from decoder.bfsk import Decoder


def decode_audio_file(path, start_sample, symbol_count, symbols, symbol_duration):
    total_samples, sample_rate = utils.import_signal_from_audio_file(path)
    decoder = Decoder(
        sample_rate=sample_rate,
        symbol_duration=symbol_duration,
        symbols=symbols,
    )
    end_sample = start_sample + symbol_count * decoder.samples_per_symbol

    if not (0 <= start_sample <= end_sample <= len(total_samples)):
        raise ValueError("Requested interval does not lie within imported array")
    samples = total_samples[start_sample:end_sample]

    decoded_signal = decoder.decode_signal(samples)

    return decoded_signal
