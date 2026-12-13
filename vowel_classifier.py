"""Record, train, and recognize isolated vowels using MATLAB-compatible data."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.cluster.vq import kmeans
from scipy.io import loadmat, savemat
from scipy.signal import lfilter


VOWELS = "aeiou"
SAMPLE_RATE = 8000
SAMPLE_COUNT = 64000


def record_sample(device=None):
    import sounddevice as sd

    clips = []
    for take in range(2):
        print(f"\aRecording take {take + 1}/2", flush=True)
        clip = sd.rec(6 * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1,
                      dtype="int16", device=device, blocking=True)
        print("\aRecording stopped", flush=True)
        clips.append(clip[SAMPLE_RATE:-SAMPLE_RATE, 0])
        if take == 0:
            time.sleep(5)
    return pre_emphasize(np.concatenate(clips).astype(float) / 32768)


def pre_emphasize(samples):
    return lfilter([1, -0.95], [1], 10 * samples)


def analysis_frames(samples):
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (SAMPLE_COUNT,) or not np.isfinite(samples).all():
        raise ValueError("Expected 64000 finite pre-emphasized samples")
    frames = np.lib.stride_tricks.sliding_window_view(samples, 256)[::128]
    tail = np.pad(samples[-128:], (0, 128))
    return np.vstack((frames, tail))


def cepstral_features(frames):
    magnitude = np.abs(np.fft.fft(frames * np.hamming(256), axis=1))
    cepstrum = np.fft.ifft(np.log(np.maximum(magnitude, np.finfo(float).eps)), axis=1)
    return cepstrum.real[:, :10].T


def extract_features(samples):
    return cepstral_features(analysis_frames(samples))


def speech_features(samples):
    frames = analysis_frames(samples)
    energy = np.mean(frames**2, axis=1)
    peak = np.percentile(energy, 95)
    if peak < 1e-7:
        raise ValueError("No speech detected. Record a clearly audible vowel.")
    voiced = energy >= max(peak * 0.02, 1e-7)
    if voiced.sum() < 8:
        raise ValueError("Too little speech detected. Hold the vowel longer.")
    # Coefficient zero primarily captures level; ignore it when scoring.
    features = cepstral_features(frames[voiced])
    features[0] = 0
    return features


def build_codebook(features, rng):
    def split(group):
        # The MATLAB implementation measures distance from a scalar reference.
        reference = group[0].mean() + rng.random()
        distances = np.linalg.norm(group - reference, axis=0)
        lower = distances < np.median(distances)
        if lower.sum() < 2:
            # Median ties can leave too few columns for the next split.
            order = np.argsort(distances, kind="stable")
            lower[order[:len(order) // 2]] = True
        return group[:, lower], group[:, ~lower]

    left, right = split(features)
    return np.column_stack([group.mean(axis=1)
                            for half in (left, right) for group in split(half)])


def classify(dictionary, codebook):
    scores = np.linalg.norm(dictionary - codebook, axis=1).mean(axis=1)
    return VOWELS[int(np.argmin(scores))]


def train_dictionary(samples, rng):
    codebooks = []
    for recordings in samples:
        features = np.concatenate(
            [speech_features(row) for row in np.atleast_2d(recordings)], axis=1
        )
        centroids, _ = kmeans(features.T, 4, seed=rng)
        codebooks.append(centroids.T)
    return codebooks


def recognize_sample(dictionary, samples):
    features = speech_features(samples).T
    scores = [
        np.min(np.sum((features[:, None] - codebook.T) ** 2, axis=2), axis=1).mean()
        for codebook in dictionary
    ]
    return VOWELS[int(np.argmin(scores))]


def dictionary_cells(codebooks):
    cells = np.empty((1, len(VOWELS)), dtype=object)
    for index, codebook in enumerate(codebooks):
        cells[0, index] = codebook
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="record five labeled training samples")
    record.add_argument("--audio", type=Path, default=Path("audio.mat"))
    record.add_argument("--device", type=int)
    train = commands.add_parser("train", help="build one codebook per training row")
    train.add_argument("--audio", type=Path, default=Path("audio.mat"))
    recognize = commands.add_parser("recognize", help="classify live or saved audio")
    recognize.add_argument("--device", type=int)
    recognize.add_argument("--audio", type=Path, help="use saved samples instead of a microphone")
    recognize.add_argument("--row", type=int, choices=range(1, 6), default=1)
    for command in (train, recognize):
        command.add_argument("--dictionary", type=Path, default=Path("dictionary.mat"))
        command.add_argument("--seed", type=int)
    args = parser.parse_args()

    if args.command == "record":
        samples = []
        for vowel in VOWELS:
            input(f"Press Enter when ready to record '{vowel}': ")
            samples.append(record_sample(args.device))
        savemat(args.audio, {"y": np.stack(samples)}, do_compression=True)
        return

    rng = np.random.default_rng(args.seed)
    if args.command == "train":
        audio = loadmat(args.audio)
        samples = audio["y"]
        if samples.shape != (len(VOWELS), SAMPLE_COUNT):
            parser.error("audio MAT file must contain y with shape (5, 64000)")
        recordings = audio["recordings"].ravel() if "recordings" in audio else samples
        dictionary = dictionary_cells(train_dictionary(recordings, rng))
        savemat(args.dictionary, {"C": dictionary, "model_version": 2}, do_compression=True)
        return

    model = loadmat(args.dictionary)
    dictionary = model["C"].ravel()
    samples = (loadmat(args.audio)["y"][args.row - 1] if args.audio
               else record_sample(args.device))
    if "model_version" in model:
        print(recognize_sample(dictionary, samples))
    else:
        print(classify(np.stack(dictionary), build_codebook(extract_features(samples), rng)))


if __name__ == "__main__":
    main()
