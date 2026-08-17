# Dataset Index

The final project uses two distinct datasets for different purposes.

## 1. Wafer real dataset

Location:

```text
data/Wafer/
```

The official UCR/TSML Wafer TRAIN and TEST files are included. Wafer is the main real-world sequence-level anomaly-detection benchmark. See:

```text
data/Wafer/README.md
```

## 2. Required Gaussian synthetic dataset

Definition and generator documentation:

```text
data/Gaussian/README.md
src/gaussian_required_data.py
```

Gaussian arrays are generated deterministically during execution and serialized under:

```text
outputs/gaussian_required/data/
```

The `data/Gaussian/` directory contains documentation only; it is not a manually downloaded dataset folder.

## Legacy data

```text
data/legacy_synthetic/
```

This material belongs to an earlier structured-dataset development stage. It is retained for provenance and old tests, but it is not selected by `configs/default.yaml` and must not be reported as the final real dataset or the required Gaussian protocol.
