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
    def __init__(
        self, sample_rate, symbol_duration, symbols, bits_per_symbol=2, preamble=""
    ):
        utils.validate_symbol_frequencies(symbols, sample_rate, symbol_duration)
        utils.validate_message(preamble, bits_per_symbol)

        self.sample_rate = sample_rate
        self.symbol_duration = symbol_duration
        self.symbols = symbols
        self.preamble = preamble

        self.samples_per_symbol = utils.validate_and_return_symbol_length(
            self.sample_rate, self.symbol_duration
        )
        self.preamble_symbols = []
        if self.preamble:
            for i in range(0, len(preamble), bits_per_symbol):
                symbol = preamble[i : i + bits_per_symbol]
                self.preamble_symbols.append(symbol)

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

    def score_preamble_at_s(self, signal, start_sample):
        """
        return the start_sample and avg. expected-tone share for one complete preamble
        if the window is correct (matches preamble at that position) score should be close to 1 (pretty sure at least...)
        """
        if not self.preamble_symbols:
            raise ValueError("cant score without preamble....")
        preamble_samples = len(self.preamble_symbols) * self.samples_per_symbol
        if not (0 <= start_sample <= len(signal) - preamble_samples):
            raise ValueError("preamble window does not fit within signal...")

        expected_shares = []

        for symbol_index, expected_symbol in enumerate(self.preamble_symbols):
            window_start = start_sample + symbol_index * self.samples_per_symbol
            window_end = window_start + self.samples_per_symbol
            window = signal[window_start:window_end]
            _, scores = self.fft_on_symbol_chunk(window)

            total = sum(scores.values())

            if total > 0:
                expected_share = scores[expected_symbol] / total
            else:
                expected_share = 0.0
            expected_shares.append(expected_share)

        score = float(np.average(expected_shares))

        return start_sample, score

    def find_preamble(self, signal, step_size, last_sample=None, start_sample=0):
        """
        return (best_start, best_score) from the candidate-start grid.

        last_sample is an inclusive limit on candidate START positions:
        last_sample=48 permits a candidate at sample 48 if it is on the search
        grid. It is capped so the complete preamble still fits in the signal.
        None searches every available position on that grid.

        Return (None, 0.0) if no candidate has a positive score.
        A positive score alone does not mean that a packet is present (could still just be background noise)
        TODO: maybe some kind of threshold or smart stochastic magic? still need some research on smarter ways to do this
        """
        if not self.preamble_symbols:
            raise ValueError("cant search without preamble...")
        if step_size <= 0:
            raise ValueError("step_size must be greater than zero...")
        if start_sample < 0:
            raise ValueError("start_sample cant be negative...")
        utils.validate_signal(signal)

        preamble_samples = len(self.preamble_symbols) * self.samples_per_symbol
        last_valid_start = len(signal) - preamble_samples
        # range() excludes its stop; +1 includes the last legal start on the grid.
        stop_sample = last_valid_start + 1
        if last_sample is not None:
            stop_sample = min(stop_sample, (last_sample + 1))

        best_start = None
        best_score = 0.0
        for candidate_start in range(start_sample, stop_sample, step_size):
            _, score = self.score_preamble_at_s(signal, candidate_start)
            if score > best_score:
                best_score = score
                best_start = candidate_start

        return best_start, best_score

    def estimate_symbol_scale(self, symbol_samples, expected_hz):
        """
        take single symbol and compare it to its expected frequency
        returns scale-factor
        """
        utils.validate_signal(symbol_samples)
        # pads the symbol with 0s to a length of 1s, needed to get fft bin-size of 1Hz
        fft_size = int(self.sample_rate)
        spectrum = np.fft.rfft(symbol_samples, n=fft_size)
        magnitudes = abs(spectrum)

        max_bin = np.argmax(magnitudes)
        if max_bin == 0:
            return None  # safety in case of passing silence into function

        measured_hz = max_bin * (self.sample_rate / fft_size)
        estimated_scale = expected_hz / measured_hz
        return estimated_scale

    def estimate_preamble_scale(self, signal, preamble_start):
        """
        goes through the found preamble and compares each symbols hz with the expected hz to determine time-scale distortion
        returns a single scale factor, made up of the weighted scale factors of the individual symbols (weights are determined by the squared frequencies of each symbol, higher frequency -> higher weight, since i noticed that higher frequencies result in more accurate scale-estimations, detailed explanation in notes)
        uses the inner 60% of each symbol, to get as clear of a symbol as possible
        """
        utils.validate_signal(signal)
        margin = round(self.samples_per_symbol * 0.2)
        running_total = 0
        weights_total = 0
        for symbol_index, expected_symbol in enumerate(self.preamble_symbols):
            window_start = (
                preamble_start + symbol_index * self.samples_per_symbol + margin
            )
            window_end = window_start + self.samples_per_symbol - margin * 2
            window = signal[window_start:window_end]
            expected_symbol_hz = self.symbols[expected_symbol]
            weight = expected_symbol_hz**2
            estimated_symbol_scale = self.estimate_symbol_scale(
                window, expected_symbol_hz
            )
            if estimated_symbol_scale is not None:
                running_total = running_total + estimated_symbol_scale * weight
                weights_total = weights_total + weight

        if running_total == 0 or weights_total == 0:
            return None

        scale = running_total / weights_total

        return scale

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
