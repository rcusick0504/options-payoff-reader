# Options Payoff Reader

A local tool for reading options profit/loss charts at expiration.

## What it Does

Upload a PNG, JPEG, or WebP, or try a built-in example. The app recognizes eight payoff shapes and estimates strikes, breakevens, and profit/loss limits when the curve and axes are readable. Use charts that already include the premium. You can confirm unreadable ticks by clicking the image. Images stay on your computer.

## Quick Start

Run from the repo with Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -c requirements.txt -r requirements-ocr.txt
python -m src.app
```

Open [localhost:5001](http://127.0.0.1:5001). The trained model is included. See [SETUP.md](SETUP.md) for OCR options, training, and tests.

![Eight supported payoff shapes](docs/figures/class_preview.png)

## Video Links

| Video | Length | Status |
|---|---|---|
| Demo | 3–5 min | Pending · [Script](videos/DEMO_SCRIPT.md) |
| Technical walkthrough | 5–10 min | Pending · [Script](videos/TECHNICAL_SCRIPT.md) |

## Evaluation

The current CNN trained on 16,000 synthetic charts across 50 style families.

| Test | Result |
|---|---|
| Familiar synthetic styles (1,600 images) | 100% |
| Held-out synthetic formats (800 images) | 100% |
| Previously inspected unfamiliar styles (800 images) | 98.375%, up from 39.875% |
| Public diagrams, combined reader | OIC 8/8, Fidelity 6/6, ASX 4/4 |

On the six Fidelity charts, maximum strike and breakeven errors were 0.14 and 0.23 in price-axis units. The audit specified profit/loss mode and used no manual ticks. OIC and Fidelity informed development. The reserved ASX set covers calls and puts only. Synthetic splits share a renderer. Real handwriting remains untested.

[Current results and limits](docs/PRODUCT_STATUS.md) · [Original experiments](docs/RESULTS.md) · [Error analysis](docs/ERROR_ANALYSIS.md)

## Individual Contributions

Riley Cusick set the project scope, chose the categories, and requested broader format support and numerical estimates. Codex generated code and documentation and ran the recorded experiments. See [ATTRIBUTION.md](ATTRIBUTION.md).
