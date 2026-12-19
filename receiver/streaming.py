import numpy as np
from decoder.mfsk import Decoder

SEARCHING = "SEARCHING"
CONFIRMING = "CONFIRMING"
RECEIVING = "RECEIVING"


class StreamingReceiver:
    def __init__(self, decoder: Decoder, search_step, threshold=0.90):
        self.decoder = decoder
        self.search_step = search_step
        self.threshold = threshold

        self.buffer = np.empty(0)
        self.buffer_start = 0

        self.state = SEARCHING
        self.search_offset = 0

        self.best_score = 0
        self.best_start = None

        self.estimated_scale = None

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
                    self.buffer_start = self.buffer_start + self.best_start
                    self.buffer = self.buffer[self.best_start :]
                    self.search_offset = 0
                    self.estimated_scale = self.decoder.estimate_preamble_scale(
                        self.buffer, 0
                    )
                    self.state = RECEIVING

        if self.state == RECEIVING:
            pass
