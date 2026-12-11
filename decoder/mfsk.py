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
        utils.validate_symbol_frequencies(symbols, sample_rate, symbol_duration)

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
        fft understands <cycles per sample> not <cycles per second> !!
        basically it compares the signal to a collection of oscillating patterns so:
        bin k  => k complete cycles within signal window
        bin 50 => 50 complete cycles within signal  window
        """
        utils.validate_signal(symbol_chunk)
        if len(symbol_chunk) != self.samples_per_symbol:
            raise ValueError(
                f"Chunk-Length({len(symbol_chunk)}) does not Match Symbol-Length({self.samples_per_symbol})"
            )

        spectrum = np.fft.rfft(symbol_chunk)
        fft_scores = {}

        for key, value in self.symbols.items():
            bin_index = round(value * self.symbol_duration)
            z = spectrum[bin_index]
            fft_score = abs(z) ** 2
            fft_scores[key] = (
                fft_score  # TODO: extend score dict to also list additional metrics and plot results (optional)
            )

        max_score = max(fft_scores.values())
        max_candidates = []
        for symbol, score in fft_scores.items():
            if score == max_score:
                max_candidates.append(symbol)

        if max_score == 0 or len(max_candidates) != 1:
            return None, fft_scores

        return max_candidates[0], fft_scores

    def decode_signal(self, signal):
        utils.validate_signal(signal)
        decoded_message = ""
        signal_chunks = self.slice_signal(signal)

        chunk_scores = []  # list of fft scores for each chunk, probably needs a better data-type at some point, but for now this will do
        for chunk in signal_chunks:
            decoded_symbol, fft_scores = self.fft_on_symbol_chunk(chunk)
            chunk_scores.append(fft_scores)

            # TODO: put symbol-verification into its own utils function
            if decoded_symbol is None:
                if max(fft_scores.values()) == 0:
                    raise ValueError(
                        "cannot decode symbol: all candidate fft scores are zero."
                    )
                raise ValueError(
                    "cannot decode symbol: multiple candidates share highest fft score."
                )

            decoded_message = decoded_message + decoded_symbol

        return decoded_message
