# Reproducing the Results

## 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run the test suite

```bash
python -m pytest -q
```

The repository test suite does not require the external Wafer files; it creates small temporary fixtures where needed.

## 3. Add the Wafer dataset

Download the Wafer TRAIN and TEST files from the UCR/TSML archive and place them at:

```text
data/Wafer/Wafer_TRAIN.ts
data/Wafer/Wafer_TEST.ts
```

See `data/Wafer/README.md` and `DATASET_CARD.md` for the exact split and label conventions.

## 4. Run the full pipeline

```bash
python experiments/run_all.py
```

To skip tests when rerunning experiments:

```bash
python experiments/run_all.py --skip-tests
```

Generated outputs are written under `outputs/` and are intentionally excluded from version control. Selected validated figures and headline metrics are committed under `docs/figures/` and `results/`.
