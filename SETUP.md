# Setup

Run from the repo root. Tested on macOS ARM64 with Python 3.12. Training supports CPU, MPS, and CUDA.

## Install

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export MPLCONFIGDIR="$PWD/tmp/matplotlib"
```

Package installation and the first MobileNet weight download need internet access.

## Quick local run with existing artifacts

The checkpoint is included. Run `python -m src.app` and open [localhost:5001](http://127.0.0.1:5001). Upload a profit/loss chart including premium (PNG, JPEG, or WebP, up to 8 MB), or try an example.

## OCR and tick correction

```sh
python -m pip install -c requirements.txt -r requirements-ocr.txt
```

RapidOCR uses bundled weights and runs offline. On macOS with Xcode command-line tools, `python -m src.ocr` builds the Apple Vision helper. The app tries Vision first when available. RapidOCR was tested on macOS.

To fix unreadable axis labels, open **Correct unreadable axis ticks** and confirm two well-separated ticks on each linear axis that needs correction.

## Train the current model

```sh
python -m src.diverse
python -m src.train_diverse --epochs 25 --train-count 16000
```

Training caches images in `data/diverse-v1/`, saves `models/cnn_diverse.pt`, and writes results to `docs/results/cnn_diverse.json`. The app uses `models/runtime.json`. The original experiments use `models/selection.json`.

## Reproduce the public-chart checks

```sh
python -m src.webcharts fetch --split development
python -m src.webcharts audit --split development --numerical --output docs/results/fidelity_automatic_audit.json
python -m src.webcharts fetch --split holdout
python -m src.webcharts audit --split holdout --output docs/results/asx_holdout_audit.json
python -m src.audit_numerics
```

The source list is in `data/web_chart_sources.json`. Downloads stay in ignored `data/web_charts/`. Audits run offline after fetching. Keep ASX separate from development if you use it as a holdout.

## Reproduce the original experiments from a clean clone

The older experiment data and checkpoints are not committed. Rebuild those experiments in this order:

```sh
python -m pytest tests/test_payoffs.py -q
python -m src.generate --preview
python -m src.generate
python -m pytest tests/test_pipeline.py -q
python -m src.train baseline
python -m src.train cnn
python -m src.train transfer
python -m src.train select
python -m src.evaluate
python -m src.report
python -m pytest -q
python -m src.app
```

Archive existing data, checkpoints, and results before regenerating. The generator refuses to overwrite an existing manifest. Baseline and transfer runs can overwrite their outputs. Use `python -m src.train cnn --rerun` to repeat completed CNN runs. Results may vary by hardware.

## Troubleshooting

- Missing checkpoint? Run the matching training command.
- Port 5001 occupied? Stop the existing server or change the port in `src/app.py`.
- MPS failing? Set `OPTIONS_DEVICE=cpu` before training.
- Load only trusted joblib artifacts. See [model notes](models/README.md) and [validation](docs/VALIDATION.md).
