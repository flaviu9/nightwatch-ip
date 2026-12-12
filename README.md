# NightWatch – Image Processing

Low-light enhancement of night-time CCTV frames (gamma, log, HE, CLAHE, Retinex, denoising) and its effect on person detection (YOLOv8).

## Structure
- `notebooks/01_lol_baseline.ipynb` – all experiments and results
- `data/` – datasets (not included, see below)

## Data
- LOL dataset: https://www.kaggle.com/datasets/soumikrakshit/lol-dataset → `data/lol_dataset/`
- LLVIP (visible + Annotations): https://github.com/bupt-ai-cz/LLVIP → 58 test frames in `data/llvip/images` and `data/llvip/annotations`

## Setup
pip install -r requirements.txt
