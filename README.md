# Network Intrusion Detection Using Machine Learning

A Random Forest model that classifies network connections as **normal** or **attack** using the NSL-KDD dataset.

## Tech Stack
- Python
- Pandas (data loading and preprocessing)
- Scikit-learn (model training and evaluation)
- VS Code

## Dataset
[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html), from the University of New Brunswick. The script downloads `KDDTrain+.txt` and `KDDTest+.txt` from a [GitHub mirror](https://github.com/defcom17/NSL_KDD) on the first run and saves them in `data/`.

## Workflow
1. Load the dataset.
2. Remove missing and duplicate rows.
3. One-hot encode `protocol_type`, `service` and `flag`.
4. Split KDDTrain+ into 80% training and 20% testing.
5. Train a Random Forest with 100 trees.
6. Evaluate on the 20% split and on KDDTest+.
7. Predict five sample connections from KDDTest+.

## Project Structure
```
.
├── main.py
├── requirements.txt
├── README.md
└── data/          (created on first run)
```

## How to Run
Windows (PowerShell):
```
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python main.py
```

macOS / Linux:
```
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python main.py
```

## Results
| Metric    | 20% split of KDDTrain+ | KDDTest+ |
|-----------|------------------------|----------|
| Accuracy  | 99.90%                 | 76.68%   |
| Precision | 99.94%                 | 96.71%   |
| Recall    | 99.84%                 | 61.11%   |
| F1-score  | 99.89%                 | 74.89%   |

KDDTest+ includes attack types that are absent from the training file, so recall drops considerably.

## Limitations
- The model misses about 39% of attacks in KDDTest+.
- NSL-KDD is an old benchmark and does not reflect modern network traffic.
- It classifies dataset records only, not live traffic.

## Future Improvements
- Tune the decision threshold and model settings using validation data.
- Test on a newer intrusion detection dataset.
