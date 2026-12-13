# Repository guide

Run from the repository root; default MAT paths are relative to the current directory.

## Python

- Launch the browser recorder with `python -m streamlit run app.py`. Training recordings and dictionaries live in the browser session; download the MAT files before closing it if you want to keep them.
- Install `requirements.txt` in the active venv. For the local sandbox venv, use `~/Code/sandbox/venv/bin/python` in place of `python`.
- `python vowel_classifier.py record` records `a, e, i, o, u` and overwrites `audio.mat`; use `--audio` to write elsewhere. `recognize` records from the default input unless `--audio` is supplied. Both commands accept `--device` with a PortAudio input index.
- Offline check: `python vowel_classifier.py recognize --audio audio.mat --seed 0`. To train without replacing the checked-in dictionary, use `python vowel_classifier.py train --dictionary trained.mat --seed 0`, then add `--dictionary trained.mat` to the recognition command.
- Python trains a nearest-centroid model with quiet-frame filtering. New dictionaries store `C` plus `model_version`; the CLI uses the legacy scoring path for unversioned MATLAB dictionaries. Browser audio exports include `y` (the first sample per vowel) and `recordings` (all samples, used by Python training).

## Original MATLAB workflows

- `saveaudio` records five training samples and overwrites the tracked `audio.mat` (`y`). `training` loads that file and overwrites the tracked `dictionary.mat` (`C`). Both MAT files are already in the repository; do not regenerate them as a routine check.
- `testing` is an interactive recognition script, not an automated test: it records from microphone device ID 1, loads `dictionary.mat`, and prints the recognized vowel. `dataaq_simple` uses two 6-second recordings with a 5-second pause, trims their ends, and pre-emphasizes the result. Use `audiodevinfo` to inspect available devices if ID 1 is unavailable.
- There is no test suite or configured build/lint workflow. A microphone-free pipeline smoke check in MATLAB is `rng(0); load audio y; load dictionary C; distance2(C, LBG(feature_vector_V2(y(1,:))))`. This prints a classification; it does not assert accuracy.

## Data flow and pitfalls

- Training/recognition share `feature_vector_V2` (10 cepstral coefficients per frame) and `LBG` (a 10-by-4 codebook). The feature extractor is designed around a 1-by-64000 pre-emphasized signal and preallocates 10-by-500 features. `distance2` expects dictionary entries in `a`, `e`, `i`, `o`, `u` order and compares corresponding codebook columns, not individual feature vectors.
- `training.m` currently uses `y(1,:)` for every iteration, not `y(i,:)`. `LBG` uses `rand`, so codebooks can vary between runs; seed the RNG for reproducible checks. Treat these as current behavior, not proof of the intended algorithm.
- `vowelClassifier.pdf` describes the assignment and intended signal-processing approach; the MATLAB implementation is the source of truth for current behavior.
