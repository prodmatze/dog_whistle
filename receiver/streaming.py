import numpy as np
from decoder.mfsk import Decoder
import math
import utils

SEARCHING = "SEARCHING"
CONFIRMING = "CONFIRMING"
RECEIVING = "RECEIVING"


class StreamingReceiver:
    def __init__(self, decoder: Decoder, search_step, threshold=0.90):
        self.decoder = decoder
        self.search_step = search_step
        self.threshold = threshold

        self.state = SEARCHING

        self.buffer = np.empty(0)
        self.buffer_start = 0
        self.search_offset = 0

        self.best_score = 0
        self.best_start = None

        self.estimated_scale = None
        self.scaled_signal_buffer = np.empty(0)
        self.next_source_position = None

        self.preamble_samples = (
            len(self.decoder.preamble_symbols) * self.decoder.samples_per_symbol
        )
        self.current_candidates = []

    def process_block(self, block):
        self.buffer = np.concatenate((self.buffer, block))
        print(f"[{self.state}] Listening...", end="\r", flush=True)
        while (
            len(self.buffer) - self.search_offset >= self.preamble_samples
            and self.state != RECEIVING
        ):
            start_sample, score = self.decoder.score_preamble_at_s(
                self.buffer, self.search_offset
            )
            print(f"Candidate Position: {start_sample}")
            print(f"Candidate Score: {score}")

            if self.state == SEARCHING:
                if score >= self.threshold:
                    self.best_score = score
                    self.best_start = start_sample
                    self.search_offset = self.search_offset + self.search_step
                    self.state = CONFIRMING
                else:
                    self.buffer = self.buffer[self.search_step :]
                    self.buffer_start = self.buffer_start + self.search_step
            elif self.state == CONFIRMING:
                if score >= self.threshold:
                    if score > self.best_score:
                        self.best_score = score
                        self.best_start = start_sample
                    self.search_offset = self.search_offset + self.search_step
                else:
                    assert self.best_start is not None
                    self.buffer_start = self.buffer_start + self.best_start
                    self.buffer = self.buffer[self.best_start :]
                    self.search_offset = 0
                    self.estimated_scale = self.decoder.estimate_preamble_scale(
                        self.buffer, 0
                    )
                    if self.estimated_scale is None:
                        raise ValueError("Could not estimate the preamble scale")
                    # calculates where actual transmission starts after taking time-scale into account, this will be the starting point to start scaling samples and putting them into scaled_signal_buffer
                    self.next_source_position = (
                        self.preamble_samples * self.estimated_scale
                    )
                    self.state = RECEIVING

        if self.state == RECEIVING:
            assert self.next_source_position is not None
            assert self.estimated_scale is not None

            scaled_samples = utils.scale_signal(
                self.buffer, 1 / self.estimated_scale, self.next_source_position
            )

            self.scaled_signal_buffer = np.concatenate(
                self.scaled_signal_buffer, scaled_samples
            )
            self.next_source_position += len(scaled_samples) * self.estimated_scale
