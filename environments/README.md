# Recorded Environment

The two `gemma4-*.freeze.txt` files originate from `environment.txt`, generated with `python -m pip freeze` during the controlled training runs on November 2, 2026. They were retrieved from the cluster on November 24, 2026. Both public snapshots are identical. Only the local build path for `packaging` has been replaced with a comment; hashes from before this cleanup are recorded in `redaction_notes.json`.

Source paths on the experiment server:

- `runs/gemma4_batch8_20261102/emotion_22855/environment.txt`
- `runs/gemma4_batch8_20261102/polarity_22854/environment.txt`

These paths are relative to the original project; its absolute user directory is omitted. The historical record has not been replaced with a freeze of the current environment.

`cluster-constraints.txt` preserves all entries with exact versions. The original `packaging` entry contained a local build path rather than a version. That path has been omitted from the public copies, and the package remains excluded from the constraints without inventing a version. `version_evidence.json` contains only versions and provenance extracted from audits; it contains no metrics, predictions, or losses.

## Installation

The snapshot corresponds to Linux with NVIDIA V100 GPUs and PyTorch `2.6.0+cu124`. Install the matching CUDA packages first, then the project dependencies, from the project root:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

To attempt to reconstruct the additional packages in the snapshot as well:

```bash
python -m pip install -r environments/cluster-constraints.txt
```

The current availability of every version has not been verified by installing them. The freeze does not record Python, the NVIDIA driver, or all system libraries, so it is not a complete environment image. It is not a specification for macOS.

The Scout and GPT-OSS audits agree on the versions they recorded (see `version_evidence.json`), but they do not provide complete freezes for those jobs. The SDK version used for GPT API calls made from the local computer is also not established by the cluster freeze. These limitations are stated explicitly to avoid attributing an exact environment to runs without supporting evidence.
