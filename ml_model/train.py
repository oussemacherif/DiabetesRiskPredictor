from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

FEATURES = [
    "HighBP", "HighChol", "BMI", "Smoker", "PhysActivity",
    "HeartDiseaseorAttack", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Age",
]
TARGET = "Diabetes_binary"
LABELS = {0: "No diabetes indicator", 1: "Prediabetes or diabetes indicator"}

sns.set_theme(style="whitegrid", palette="crest")
df = pd.read_csv(DATA)
selected = df[FEATURES + [TARGET]].copy()
X = selected[FEATURES]
y = selected[TARGET].astype(int)

selected.describe().T.round(4).to_csv(ART / "descriptive_statistics.csv")
selected.isna().sum().rename("missing_values").to_frame().to_csv(ART / "missing_values.csv")
y.value_counts().rename_axis("class").rename("count").to_csv(ART / "class_distribution.csv")

fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for ax, feature in zip(axes.flat, FEATURES):
    if selected[feature].nunique() <= 2:
        selected[feature].value_counts().sort_index().plot(kind="bar", ax=ax, color="#0f9f9a")
        ax.set_xticklabels(["No / 0", "Yes / 1"], rotation=0)
    else:
        sns.histplot(selected[feature], kde=True, ax=ax, color="#0f9f9a")
    ax.set_title(feature)
    ax.set_xlabel("")
fig.delaxes(axes.flat[-1])
fig.suptitle("CDC Diabetes Health Indicators: selected input distributions", y=1.01, fontsize=16, fontweight="bold")
fig.tight_layout()
fig.savefig(ART / "feature_distributions.png", dpi=160, bbox_inches="tight")
plt.close(fig)

corr = selected.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, cmap="vlag", center=0, ax=ax)
ax.set_title("Correlation matrix", fontweight="bold")
fig.tight_layout()
fig.savefig(ART / "correlation_matrix.png", dpi=160, bbox_inches="tight")
plt.close(fig)

corr_target = corr[TARGET].drop(TARGET).sort_values()
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=corr_target.values, y=corr_target.index, ax=ax, color="#0f9f9a")
ax.set_title("Selected feature correlation with target", fontweight="bold")
ax.set_xlabel("Pearson correlation")
fig.tight_layout()
fig.savefig(ART / "target_correlations.png", dpi=160, bbox_inches="tight")
plt.close(fig)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, prob)),
}
pd.DataFrame([metrics]).round(4).to_csv(ART / "metrics.csv", index=False)

cm = confusion_matrix(y_test, pred)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="crest", cbar=False, ax=axes[0])
axes[0].set_title("Confusion matrix")
axes[0].set_xlabel("Predicted class")
axes[0].set_ylabel("Actual class")
axes[0].set_xticklabels([LABELS[0], LABELS[1]], rotation=15, ha="right")
axes[0].set_yticklabels([LABELS[0], LABELS[1]], rotation=0)
fpr, tpr, _ = roc_curve(y_test, prob)
axes[1].plot(fpr, tpr, color="#0f9f9a", label=f"ROC AUC = {metrics['roc_auc']:.3f}")
axes[1].plot([0, 1], [0, 1], "--", color="#10232d")
axes[1].set_title("ROC curve")
axes[1].set_xlabel("False-positive rate")
axes[1].set_ylabel("True-positive rate")
axes[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig(ART / "evaluation_plots.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Residual plot: observed class minus predicted probability
sample = pd.Series(y_test.values - prob).sample(3000, random_state=42)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(prob[sample.index], sample.values, s=5, alpha=0.4)
ax.axhline(0, color="black", linestyle="--")
ax.set(title="Residual plot", xlabel="Predicted probability", ylabel="Residual (y - p)")
fig.tight_layout()
fig.savefig(ART / "residual_plot.png", dpi=160)
plt.close(fig)

classifier = model.named_steps["classifier"]
coefficients = pd.DataFrame({"feature": FEATURES, "coefficient": classifier.coef_[0]})
coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()
coefficients.sort_values("absolute_coefficient", ascending=False).drop(columns="absolute_coefficient").to_csv(ART / "coefficients.csv", index=False)
joblib.dump(model, ART / "model.joblib")

metadata = {
    "dataset": "CDC Diabetes Health Indicators (BRFSS 2015)",
    "source": "UCI Machine Learning Repository dataset 891 / CDC BRFSS 2015",
    "observations": int(len(df)),
    "features": FEATURES,
    "target": TARGET,
    "target_labels": LABELS,
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "test_size_fraction": 0.2,
    "random_state": 42,
    "model": "StandardScaler + balanced LogisticRegression",
    "missing_values_total": int(selected.isna().sum().sum()),
    "metrics": metrics,
}
(ART / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

samples = X_test.head(5).copy()
samples["actual"] = y_test.head(5).values
samples["predicted"] = pred[:5]
samples["probability_positive"] = prob[:5]
samples.to_csv(ART / "sample_predictions.csv", index=False)

report = f'''# Diabetes Risk Predictor — Rapport de mini-projet

## 1. Introduction et objectif

Ce mini-projet met en œuvre une chaîne complète de Machine Learning : analyse exploratoire, préparation des données, classification, évaluation, API Flask et application web. L'objectif est d'estimer un indicateur de prédiabète ou de diabète à partir de réponses de santé et de mode de vie compréhensibles par un utilisateur. Le résultat est pédagogique et ne constitue pas un diagnostic.

## 2. Description du jeu de données

Le jeu de données **CDC Diabetes Health Indicators** contient **{len(df):,} observations**, 21 variables de santé et de mode de vie, et une cible binaire. Cette version utilise {len(FEATURES)} variables adaptées à une interface client : `HighBP`, `HighChol`, `BMI`, `Smoker`, `PhysActivity`, `HeartDiseaseorAttack`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk` et `Age`. Le contrôle de qualité trouve **{int(selected.isna().sum().sum())} valeur manquante**.

La cible `Diabetes_binary` vaut 0 pour l'absence d'indicateur de diabète et 1 pour le groupe prédiabète ou diabète. Les visualisations `feature_distributions.png`, `correlation_matrix.png` et `target_correlations.png` décrivent les données et les relations entre les variables.

## 3. Modélisation et justification

Les données sont séparées avec 80 % pour l'apprentissage et 20 % pour le test, avec `random_state=42` et une stratification de la cible. Le modèle est une pipeline `StandardScaler + LogisticRegression(class_weight="balanced")`. La pondération équilibrée aide le modèle à ne pas ignorer la classe minoritaire.

## 4. Évaluation du modèle

| Métrique | Valeur |
|---|---:|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1-score | {metrics['f1']:.4f} |
| ROC-AUC | {metrics['roc_auc']:.4f} |

Le graphique `evaluation_plots.png` contient la matrice de confusion et la courbe ROC. La matrice montre les bonnes et mauvaises classifications pour chaque classe. Le rappel est particulièrement important ici, car manquer un cas du groupe prédiabète ou diabète est plus préoccupant qu'une simple erreur de démonstration.

## 5. Déploiement : API et application web

Flask sert l'interface et expose `GET /api/health` ainsi que `POST /api/predict`. Le corps JSON contient les {len(FEATURES)} champs client sélectionnés. L'API renvoie la classe prédite, son libellé, la probabilité estimée et le nom du modèle.

L'application web présente des champs compréhensibles, un bouton d'exemple, un état de chargement, des messages d'erreur et une carte de résultat. Le navigateur appelle l'API sans recharger la page.

## 6. Conclusion et limites

Le dataset est adapté à une démonstration client parce que les variables correspondent à des questions de santé et de mode de vie. Les données proviennent d'une enquête et la sortie est un indicateur statistique, pas une décision clinique. Une validation externe, une analyse d'équité et une validation médicale seraient nécessaires avant toute utilisation réelle.

## Annexes et reproductibilité

Exécuter `pip install -r requirements.txt`, puis `python ml_model/train.py` et `python backend/app.py`. Les figures, métriques, métadonnées, prédictions d'exemple et modèle sérialisé sont générés dans `ml_model/artifacts/`.
'''
(ROOT.parent / "report.md").write_text(report, encoding="utf-8")
print(json.dumps({"metrics": metrics, "artifacts": sorted(p.name for p in ART.iterdir())}, indent=2))
