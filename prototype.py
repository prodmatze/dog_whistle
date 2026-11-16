import numpy as np
import sounddevice as sd
import soundfile as sf

# GLOBALS
SR = 48000  # sample-rate

playback_time = 1  # playback-time in seconds
frequency_hz = 1000  # constant hz to play
amplitude = 0.1  # max amplitude


def generate_array(sample_rate, playback_time, frequency_hz, amplitude):
    total_samples = round(sample_rate * playback_time)
    n = np.arange(total_samples)
    time_s = n / sample_rate

    samples = amplitude * np.sin(2 * np.pi * frequency_hz * time_s)
    return samples


if __name__ == "__main__":
    samples_array = generate_array(SR, playback_time, frequency_hz, amplitude)
    sd.play(data=samples_array, samplerate=SR, device="SoundCore 2")
    sd.wait()
