# Diabetes Health Insight

A complete Machine Learning mini-project for the L3 course: exploratory analysis, classification, evaluation, Flask API, and a React/Vite client interface.

## Dataset and model

The project uses the **CDC Diabetes Health Indicators** dataset from the CDC BRFSS 2015 survey, distributed through the UCI Machine Learning Repository dataset 891. It contains 253,680 survey responses, 21 available health and lifestyle features, and no missing values.

The trained version selects 11 client-friendly inputs:

```text
HighBP, HighChol, BMI, Smoker, PhysActivity,
HeartDiseaseorAttack, GenHlth, MentHlth, PhysHlth, DiffWalk, Age
```

The target is `Diabetes_binary`:

```text
0 = no diabetes indicator
1 = prediabetes or diabetes indicator
```

The model is a `StandardScaler + LogisticRegression(class_weight="balanced")` pipeline. The class weighting helps the model pay attention to the smaller positive class.

Dataset documentation: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 ml_model/train.py
cd frontend && npm install && npm run build && cd ..
python3 backend/app.py
```

Then open `http://127.0.0.1:3000`.

Flask serves the compiled React application and the prediction API from the same origin, so browser requests do not require CORS configuration.

## Client workflow

The web interface asks understandable questions about blood pressure, cholesterol, BMI, smoking, physical activity, heart-disease history, general health, recent mental and physical health, walking difficulty, and age group.

The **Use example profile** button fills a demonstration profile. The **See educational result** button sends the answers to Flask and displays the predicted class and estimated positive-class probability. The page is an educational risk-awareness demo, not a medical diagnosis or clinical decision tool.

## Project architecture

```text
frontend/   React/Vite client interface and compiled dist files
backend/    Flask API and web server
ml_model/   CDC data, training script, saved model, metrics, plots, and metadata
```

## API

`GET /api/health` returns the service status, selected features, task, and class labels.

`POST /api/predict` accepts JSON with the 11 selected feature names:

```json
{
  "HighBP": 1,
  "HighChol": 1,
  "BMI": 28,
  "Smoker": 0,
  "PhysActivity": 1,
  "HeartDiseaseorAttack": 0,
  "GenHlth": 2,
  "MentHlth": 2,
  "PhysHlth": 1,
  "DiffWalk": 0,
  "Age": 5
}
```

Example response:

```json
{
  "prediction": 0,
  "label": "No diabetes indicator",
  "probability": 0.3295,
  "model": "Balanced logistic regression",
  "target": "Diabetes_binary"
}
```

Example call:

```bash
curl -X POST http://127.0.0.1:3000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"HighBP":1,"HighChol":1,"BMI":28,"Smoker":0,"PhysActivity":1,"HeartDiseaseorAttack":0,"GenHlth":2,"MentHlth":2,"PhysHlth":1,"DiffWalk":0,"Age":5}'
```

## Generated artifacts

Running `python3 ml_model/train.py` creates:

- `ml_model/artifacts/model.joblib`
- `metrics.csv`
- `metadata.json`
- `class_distribution.csv`
- `descriptive_statistics.csv`
- `missing_values.csv`
- `coefficients.csv`
- `sample_predictions.csv`
- `feature_distributions.png`
- `correlation_matrix.png`
- `target_correlations.png`
- `evaluation_plots.png`, containing a confusion matrix and ROC curve

## Requirements and limitations

The UCI record identifies the dataset as a binary classification problem with health, lifestyle, and demographic variables. The model predicts a statistical class based on survey patterns. It does not measure blood glucose, confirm diabetes, or replace a clinician.

Real deployment would require external validation, privacy controls, bias and fairness analysis, medical review, and compliance with applicable health-data regulations.
