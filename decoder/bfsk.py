import numpy as np

from utils import (
    validate_and_return_symbol_length,
    validate_signal,
)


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

        self.samples_per_symbol = validate_and_return_symbol_length(
            self.sample_rate, self.symbol_duration
        )

        self.reference_tones = generate_reference_arrays(
            self.symbols, self.sample_rate, self.samples_per_symbol
        )

    def slice_signal(self, signal):
        # TODO: later, when short/incomplete symbol-chunks at the end, slice the reference tones to match the short symbol and then compare
        # TODO: can be done via reference[:len(chunk)]
        # for now, lets just reject incomplete symbol chunks
        if len(signal) % self.samples_per_symbol != 0:
            raise ValueError("Signal ends with an incomplete symbol")

        signal_chunks = []

        for i in range(0, len(signal), self.samples_per_symbol):
            signal_chunks.append(signal[i : i + self.samples_per_symbol])
            # slicing stops at the arrays end, without raising error or adding padding
            # so if signal is 250 long for example, signal[200:300] results in a length of 50
            # very nice feature if you ask me...

        return signal_chunks

    def quadrature_correlation(self, symbol_chunk):
        validate_signal(symbol_chunk)
        if len(symbol_chunk) != self.samples_per_symbol:
            raise ValueError(
                f"Chunk-Length({len(symbol_chunk)}) does not Match Symbol-Length({self.samples_per_symbol})"
            )
        result_0_sin = np.dot(symbol_chunk, self.reference_tones["reference_0_sin"])
        result_0_cos = np.dot(symbol_chunk, self.reference_tones["reference_0_cos"])
        result_1_sin = np.dot(symbol_chunk, self.reference_tones["reference_1_sin"])
        result_1_cos = np.dot(symbol_chunk, self.reference_tones["reference_1_cos"])

        p_0 = result_0_sin**2 + result_0_cos**2
        p_1 = result_1_sin**2 + result_1_cos**2

        return {"p_0": p_0, "p_1": p_1}

    def classify_correlation_result(self, correlation_result):
        if correlation_result["p_0"] == correlation_result["p_1"]:
            raise ValueError(
                "Symbol correlation resulted in equal Values for both candidates - cant decode symbol reliably."
            )
        decoded_symbol = ""
        if correlation_result["p_0"] > correlation_result["p_1"]:
            decoded_symbol = "0"
        else:
            decoded_symbol = "1"

        return decoded_symbol

    def decode_signal(self, signal):
        validate_signal(signal)
        decoded_message = ""
        signal_chunks = self.slice_signal(signal)

        for chunk in signal_chunks:
            symbol_correlation = self.quadrature_correlation(chunk)
            decoded_symbol = self.classify_correlation_result(symbol_correlation)

            decoded_message = decoded_message + decoded_symbol

        return decoded_message
