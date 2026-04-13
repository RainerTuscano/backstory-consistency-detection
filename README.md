# Backstory Consistency Detection (IIT Kharagpur Hackathon)

A machine learning system to detect inconsistencies between a character's backstory and narrative.

## Features
- Hybrid ML model (Neural + SVM)
- Semantic feature extraction from BDH activations
- End-to-end prediction pipeline
- Hackathon-ready training and inference scripts

## Tech Stack
- PyTorch
- scikit-learn
- NumPy
- NLP

## Setup
```bash
pip install -r requirements.txt
python run.py
```

## Project Files
- `run.py` runs inference on `test.csv` and writes `results.csv`
- `main.py` supports training, prediction, and falsification modes
- `train.csv` and `test.csv` provide the structured dataset inputs

## Context

Built during a hackathon at IIT Kharagpur.
