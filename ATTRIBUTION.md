# Attribution

## AI assistance

I supplied the research question, eight chart categories, experiment goals, and assignment requirements. I worked with OpenAI Codex on learning.py, payoffs.py, predict.py, and report.py. Codex took most of the work generating the rest of the code, while I verified that it worked as intended. I tested the app with public charts and worked with Codex to fix issues.

## Data and models

- Training charts are synthetic. The renderer uses option equations and sample premiums. Pen, pencil, and chalk styles are simulated.
- OIC and Fidelity diagrams were used in development audits. ASX diagrams were held back for a small publisher check. These images were excluded from training and are downloaded locally. See the [source list](data/web_chart_sources.json) and [OIC audit](docs/results/web_development_audit.json).
- The original transfer experiment used [torchvision MobileNetV3 Small ImageNet-1K V1 weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). ImageNet itself is not distributed here.
- Text recognition uses Apple Vision or RapidOCR with bundled PaddleOCR weights and ONNX Runtime. Chart fonts come from Pillow and Matplotlib.

## Software and references

Core libraries include NumPy, SciPy, Pillow, Matplotlib, PyTorch, torchvision, scikit-learn, joblib, and Flask. Tests use pytest. See [core requirements](requirements.txt) and [OCR requirements](requirements-ocr.txt) for versions.

- [ChartQA (Masry et al., 2022)](https://aclanthology.org/2022.findings-acl.177/) motivated the chart-reading task. This project uses its own synthetic charts and public options examples for evaluation.
- [MobileNetV3](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html) informed the transfer comparison.
- [OIC strategy diagrams](https://www.optionseducation.org/strategies/all-strategies/long-call) helped check payoff shapes.
