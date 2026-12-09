# Mental Health Risk Neural Network (PyTorch)

A PyTorch deep learning project trained for **100 epochs** on a synthetic tabular mental health & lifestyle dataset.

> **Disclaimer:** All data and predictions in this repository are **synthetic and for educational demonstration only**. This is not a clinical or diagnostic tool.

## Live Demo
Try the [Mental Health NN educational demo on Render](https://mental-health-nn-demo.onrender.com/). The demo runs the model in your browser and does not send or save profile entries.

## Project Files
- `mental_health_nn_colab.ipynb` — Self-contained notebook for Google Colab
- `generate_dataset.py` — Generates `data/mental_health_dataset.csv` (2,500 samples, 12 features, 3 classes)
- `model.py` — Defines `MentalHealthNet`, a 4-layer PyTorch MLP (`12 -> 64 -> 32 -> 16 -> 3`)
- `train.py` — Trains for 100 epochs, evaluates on the test split, and saves `models/best_mental_health_nn.pt` + `outputs/training_curves.png`
- `predict.py` — Runs sample inference using the saved checkpoint
- `requirements.txt` — Python dependencies

## Run in Google Colab
Upload `mental_health_nn_colab.ipynb` to [colab.research.google.com](https://colab.research.google.com) and click **Runtime → Run all**.

## Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python generate_dataset.py
python train.py
python predict.py
```
