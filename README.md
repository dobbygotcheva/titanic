# Titanic

Predicts which passengers survived the Titanic sinking.

The model is trained on `train.csv` and writes predictions for `test.csv` to `submission.csv`. It uses class, sex, age, fare, family size, name title, cabin deck, and ticket prefix. Missing values are filled from the training set. Gradient boosting and a random forest are averaged together. Five-fold cross-validation accuracy on the training set is about 83%.

## Results

About 37.8% of test passengers are predicted to survive, close to the 38.4% survival rate in the training set.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn pandas numpy
.venv/bin/python solve.py
```

## Files

| File | Role |
|---|---|
| `train.csv` | Passengers with a known survival label |
| `test.csv` | Passengers to predict |
| `solve.py` | Training and prediction |
| `submission.csv` | Predicted survival for each test passenger |
| `gender_submission.csv` | Sample submission format |
