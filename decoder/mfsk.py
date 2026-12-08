import numpy as np
import utils


def generate_reference_arrays(symbols, sample_rate, samples_per_symbol):
    delta_theta_0 = 2 * np.pi * (symbols["0"] / sample_rate)
    delta_theta_1 = 2 * np.pi * (symbols["1"] / sample_rate)

    n = np.arange(samples_per_symbol)

    samples_0_sin = np.sin(delta_theta_0 * n)
    samples_0_cos = np.cos(delta_theta_0 * n)

    samples_1_sin = np.sin(delta_theta_1 * n)
    samples_1_cos = np.cos(delta_theta_1 * n)

    return {
        "reference_0_sin": samples_0_sin,
        "reference_0_cos": samples_0_cos,
        "reference_1_sin": samples_1_sin,
        "reference_1_cos": samples_1_cos,
    }


class Decoder:
    def __init__(self, sample_rate, symbol_duration, symbols):
        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols

        self.samples_per_symbol = utils.validate_and_return_symbol_length(
            self.sample_rate, self.symbol_duration
        )

        # self.reference_tones = generate_reference_arrays(
        #     self.symbols, self.sample_rate, self.samples_per_symbol
        # )

    def slice_signal(self, signal):
        if len(signal) % self.samples_per_symbol != 0:
            raise ValueError("Signal ends with an incomplete symbol")

        signal_chunks = []

        for i in range(0, len(signal), self.samples_per_symbol):
            signal_chunks.append(signal[i : i + self.samples_per_symbol])
            # slicing stops at the arrays end, without raising error or adding padding
            # so if signal is 250 long for example, signal[200:300] results in a length of 50
            # very nice feature if you ask me...

        print(f"signal_chunks: {signal_chunks}")
        return signal_chunks

    def fft_on_symbol_chunk(self, symbol_chunk):
        """
        return fft result for single encoded symbol
        """
        utils.validate_signal(symbol_chunk)
        if len(symbol_chunk) != self.samples_per_symbol:
            raise ValueError(
                f"Chunk-Length({len(symbol_chunk)}) does not Match Symbol-Length({self.samples_per_symbol})"
            )

        spectrum = np.fft.rfft(symbol_chunk)
        p_max = 0
        max_candidate = ""

        for key, value in self.symbols.items():
            bin_index = round(
                value * 0.1
            )  # apparently the fft bin-indexes are relative to symbol_length?? TODO: need to swap 0.1 for 'symbol_duration', research exact math/reason!
            z = spectrum[bin_index]
            fft_score = abs(z) ** 2

            if fft_score > p_max:
                p_max = fft_score
                max_candidate = key

        return max_candidate

    def decode_signal(self, signal):
        utils.validate_signal(signal)
        decoded_message = ""
        signal_chunks = self.slice_signal(signal)

        for chunk in signal_chunks:
            decoded_symbol = self.fft_on_symbol_chunk(chunk)

            decoded_message = decoded_message + decoded_symbol

        return decoded_message
