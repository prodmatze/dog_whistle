import soundfile as sf
import sounddevice as sd
import os
import time
import numpy as np


def stream_microphone(device, sample_rate, block_size):
    with sd.InputStream(
        device=device,
        samplerate=sample_rate,
        blocksize=block_size,
        channels=1,
        dtype="float32",
    ) as stream:
        while True:
            data, overflowed = stream.read(block_size)
            if overflowed:
                print("Warning! Mic-Input-Buffer overflowed!")
            block = data[:, 0]
            if len(block) == 0:
                break
            yield block, stream.samplerate


def stream_audio_file(path, block_size, realtime=False):
    """
    takes audiofile and streams its content in blocks of n-size
    each yield returns a 1d sample-array(with n-samples) and the files sample_rate
    the last yield returns one block with all remaining samples

    "realtime=True" streams the file in real-time
    """
    if not os.path.isfile(path):
        raise FileNotFoundError

    with sf.SoundFile(path) as audio_file:
        sample_rate = audio_file.samplerate
        t_start = time.perf_counter()
        while True:
            block = audio_file.read(block_size, always_2d=True)[:, 0]
            if len(block) == 0:
                break
            if realtime:
                t_target = t_start + audio_file.tell() / sample_rate
                t_remaining = t_target - time.perf_counter()
                if t_remaining > 0:
                    time.sleep(t_remaining)
            yield block, sample_rate


if __name__ == "__main__":
    path = "./data/input/brown_fox_test_recording.wav"
    total_samples = 0
    block_count = 0
    start = time.perf_counter()

    for block, sample_rate in stream_microphone(
        device="pipewire", sample_rate=48000, block_size=1024
    ):
        peak = np.max(np.abs(block))
        print(f"Peak amplitude: {peak}", end="\r", flush=True)
    # for block, sample_rate in stream_audio_file(path, 1024, realtime=True):
    #     total_samples += len(block)
    #     block_count += 1
    #     elapsed = time.perf_counter() - start
    #     print(f"Time elapsed: {elapsed}s")
    #
    # print(f"Sample rate: {sample_rate}")
    # print(f"Total samples: {total_samples}")
    # print(f"Total blocks: {block_count}")
    # print(f"Last block length: {len(block)}")
