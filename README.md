# Sequence Anomaly Detection with OC-SVM, HMM/Viterbi, and HMAD

This project studies anomaly detection in sequential data using **One-Class SVM**, **Hidden Markov Models**, **Viterbi decoding**, and a simplified **HMAD** approach.

It was originally developed for a university machine learning course. I handled most of the implementation, code integration and cleanup, experiments, evaluation, result analysis, and the technical report.

The main experiments are performed on the **Wafer** time-series dataset and on a controlled synthetic Gaussian dataset.

[Technical Report](docs/technical_report.pdf)

## What I wanted to investigate

The main question was whether a sequence-aware representation based on hidden states could improve anomaly detection compared with simpler fixed-vector representations.

I compared several approaches:

* OC-SVM on flattened sequences
* OC-SVM on global statistical features
* OC-SVM on window-based features
* Gaussian HMMs
* log-space Viterbi decoding
* a simplified HMAD pipeline based on Viterbi state sequences
* an all-one-state ablation
* controlled Gaussian anomaly experiments

## Main results

| Method / Experiment                       |             Result |
| ----------------------------------------- | -----------------: |
| Wafer — OC-SVM with 5-window features     | ROC-AUC **0.9958** |
| Wafer — simplified HMAD                   | ROC-AUC **0.3402** |
| Wafer — all-one-state ablation            | ROC-AUC **0.5123** |
| Gaussian — 20-step anomaly block          | ROC-AUC **1.0000** |
| Gaussian — Viterbi localization           |      F1 **0.9907** |
| Gaussian — 5-step anomaly block with HMAD | ROC-AUC **0.5254** |

One of the more interesting results was that **HMAD performed poorly on the Wafer dataset**, even though it uses a more structured sequential representation.

I checked several possible implementation issues, including:

* anomaly-score direction
* label handling
* train/test leakage
* transition normalization
* feature construction
* duplicated samples

I did not find an issue that explained the result.

My current interpretation is that the compact HMM-based representation loses important local waveform information, while the window-based OC-SVM keeps that information and performs much better.

## Wafer experiment

For Wafer, only normal training samples are used to fit the one-class models.

* Training sequences: 1,000
* Normal training sequences used for fitting: 903
* Test sequences: 6,164
* Normal test samples: 5,499
* Anomalous test samples: 665
* Sequence length: 152

Feature scaling is fitted only on the training set.

The best baseline was an OC-SVM using statistics extracted from five local windows of each sequence.

![Wafer ROC curves](docs/figures/wafer_roc_curves.png)

## HMM and Viterbi

I also implemented the HMM and Viterbi parts separately so that they could be tested before integrating them into the anomaly-detection pipeline.

The Viterbi decoder is implemented in **log space** to avoid numerical underflow for long sequences.

The synthetic experiments were useful because the exact anomalous interval is known. This makes it possible to evaluate not only whether a sequence is anomalous, but also whether the hidden-state sequence can locate the anomaly.

![Viterbi localization](docs/figures/gaussian_viterbi_localization.png)

For sufficiently strong anomaly blocks, Viterbi localization worked very well. The performance dropped when anomaly intervals became shorter or less distinguishable from the normal process.

## Simplified HMAD pipeline

The simplified HMAD implementation follows this general pipeline:

```text
Sequence
   ↓
HMM / Viterbi decoding
   ↓
Hidden-state sequence
   ↓
Transition counts + state-conditioned statistics
   ↓
Feature vector
   ↓
One-Class SVM
   ↓
Anomaly score
```

The goal was to test whether hidden-state dynamics could provide a useful representation for one-class classification.

On the controlled Gaussian data this representation can capture useful structure, but on Wafer it was substantially weaker than the window-based baseline.

## Repository structure

```text
.
├── configs/
├── data/
├── docs/
│   ├── figures/
│   └── technical_report.pdf
├── experiments/
├── results/
├── scripts/
├── src/
├── tests/
├── DATASET_CARD.md
├── REPRODUCING_RESULTS.md
└── requirements.txt
```

### `src/`

Contains the main implementation:

* OC-SVM baselines
* HMM utilities
* Markov-chain utilities
* Viterbi decoder
* HMAD features
* evaluation functions
* dataset loaders

### `experiments/`

Contains the scripts used to reproduce the main experiments and parameter sweeps.

### `tests/`

Unit and integration tests for the main components of the pipeline.

## Running the project

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

Run the tests:

```bash
python -m pytest -q
```

The current version passes:

```text
51 passed
```

To reproduce the Wafer experiments, place:

```text
Wafer_TRAIN.ts
Wafer_TEST.ts
```

inside:

```text
data/Wafer/
```

and run:

```bash
python experiments/run_all.py
```

More details are available in [REPRODUCING_RESULTS.md](REPRODUCING_RESULTS.md).

## What I learned from this project

The main takeaway for me was that adding temporal structure does not automatically improve anomaly detection.

The representation matters at least as much as the model itself.

For Wafer, relatively simple local statistics preserved the information needed to separate normal and anomalous sequences, while the low-dimensional hidden-state representation removed too much detail.

The synthetic experiments were also useful for separating two different questions:

1. Can a model classify a complete sequence as anomalous?
2. Can it identify where the anomalous behavior occurs?

Those two objectives do not necessarily improve together.

## Report

The full methodology, experiments, ablations, sensitivity analyses, and additional figures are available in the:

**[Technical Report](docs/technical_report.pdf)**
