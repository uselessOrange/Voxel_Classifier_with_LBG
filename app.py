"""Browser recording interface for the vowel classifier."""

from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat, wavfile
import streamlit as st

from vowel_classifier import (
    SAMPLE_RATE,
    VOWELS,
    dictionary_cells,
    pre_emphasize,
    recognize_sample,
    speech_features,
    train_dictionary,
)


def browser_sample(takes):
    clips = []
    for number, take in enumerate(takes, start=1):
        if take is None:
            raise ValueError(f"Record take {number} first.")
        rate, samples = wavfile.read(BytesIO(take.getvalue()))
        if rate != SAMPLE_RATE or samples.ndim != 1 or samples.dtype != np.int16:
            raise ValueError(f"Take {number} must be 8 kHz mono PCM audio.")
        if len(samples) < 6 * SAMPLE_RATE:
            raise ValueError(f"Take {number} is too short. Record for at least six seconds.")
        clips.append(samples[SAMPLE_RATE:5 * SAMPLE_RATE])
    return pre_emphasize(np.concatenate(clips).astype(float) / 32768)


def recording_inputs(key):
    return [st.audio_input(f"Take {i}", sample_rate=SAMPLE_RATE, key=f"{key}-{i}")
            for i in (1, 2)]


def mat_bytes(**variables):
    output = BytesIO()
    savemat(output, variables, do_compression=True)
    return output.getvalue()


def main():
    st.title("Vowel classifier")
    st.write("Allow microphone access. For each sample, record the same vowel twice. "
             "Let each take run for at least six seconds before stopping it. "
             "The classifier uses seconds 1–5 from each take.")
    recordings = st.session_state.setdefault("vowel_recordings", {})
    if "recordings" in st.session_state:
        recordings.update({label: [sample] for label, sample in
                           st.session_state.pop("recordings").items()})
        st.session_state.pop("trained_dictionary", None)
    training, testing = st.tabs(["Training", "Testing"])

    with training:
        st.caption("Save several distinct samples per vowel. Clear or replace both takes before saving another sample.")
        vowel = st.selectbox("Vowel to record", list(VOWELS))
        st.caption(f"Saved for '{vowel}': {len(recordings.get(vowel, []))}")
        takes = recording_inputs(f"train-{vowel}")
        if st.button("Save training sample"):
            try:
                sample = browser_sample(takes)
                speech_features(sample)
                saved = recordings.setdefault(vowel, [])
                if any(np.array_equal(sample, previous) for previous in saved):
                    raise ValueError("This sample is already saved. Record two new takes.")
                saved.append(sample)
                st.session_state.pop("trained_dictionary", None)
                st.success(f"Saved '{vowel}' for this session.")
            except ValueError as error:
                st.error(str(error))
        missing = [label for label in VOWELS if label not in recordings]
        if missing:
            st.caption("Still needed: " + ", ".join(missing))
        if st.button("Train classifier", disabled=bool(missing)):
            st.session_state["trained_dictionary"] = train_dictionary(
                [recordings[label] for label in VOWELS], np.random.default_rng(0)
            )
            st.success("Trained. Open Testing to try a new recording.")
        if not missing:
            samples = np.stack([recordings[label][0] for label in VOWELS])
            groups = np.empty((1, len(VOWELS)), dtype=object)
            for index, label in enumerate(VOWELS):
                groups[0, index] = np.stack(recordings[label])
            st.download_button("Download training audio", mat_bytes(y=samples, recordings=groups), "audio.mat")
        if "trained_dictionary" in st.session_state:
            cells = dictionary_cells(st.session_state["trained_dictionary"])
            st.download_button("Download trained dictionary", mat_bytes(C=cells, model_version=2), "dictionary.mat")

    with testing:
        dictionary = st.session_state.get("trained_dictionary")
        if dictionary is None:
            dictionary = bundled_dictionary()
            st.caption("Using a model trained on the bundled recordings until you train one.")
        else:
            st.caption("Using the dictionary you trained in this session.")
        takes = recording_inputs("test")
        if st.button("Recognize vowel"):
            try:
                sample = browser_sample(takes)
                st.success(f"Recognized vowel: {recognize_sample(dictionary, sample)}")
            except ValueError as error:
                st.error(str(error))


@st.cache_data
def bundled_dictionary():
    samples = loadmat(Path(__file__).with_name("audio.mat"))["y"]
    return train_dictionary(samples, np.random.default_rng(0))


if __name__ == "__main__":
    main()
