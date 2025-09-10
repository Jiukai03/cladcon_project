import os
import pandas as pd
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Pfade zu Daten und Ausgabeordner
TRAIN_X = "rfe_selected_tissue_fold0/X_train_rfe.csv"
TEST_X  = "rfe_selected_tissue_fold0/X_test_rfe.csv"
TRAIN_Y = "preprocessed_tissue/0/train/labels.txt"
TEST_Y  = "preprocessed_tissue/0/test/labels.txt"
LABEL_NAMES = "preprocessed_tissue/0/label_names.txt"
OUTDIR = "results"

# Ordner fuer Ergebnisse anlegen (falls nicht vorhanden)
os.makedirs(OUTDIR, exist_ok=True)

print("Loading data...")
# Eingabedaten laden (Features)
X_train = pd.read_csv(TRAIN_X, index_col=0)
X_test  = pd.read_csv(TEST_X, index_col=0)

# Ziel-Labels laden und auf Laenge der Features zuschneiden
y_train = pd.read_csv(TRAIN_Y, header=None).iloc[:len(X_train), 0].astype(int)
y_test  = pd.read_csv(TEST_Y, header=None).iloc[:len(X_test), 0].astype(int)

# Klassenbezeichner optional laden (falls Datei existiert)
class_names = None
if os.path.exists(LABEL_NAMES):
    with open(LABEL_NAMES) as f:
        class_names = [ln.strip() for ln in f if ln.strip()]

print("Training EBM (no interactions, faster rounds)...")
# EBM-Klassifikator ohne Interaktionen (schneller, uebersichtliche Multi-Klasse)
ebm = ExplainableBoostingClassifier(
    random_state=42,
    interactions=0,   # keine Paar-Terme
    max_rounds=2000,  # Trainingsrunden; bei Bedarf erhoehen
    n_jobs=-1
)
# Modell trainieren
ebm.fit(X_train, y_train)

print("Evaluating on test set...")
# Vorhersage und einfache Metriken
y_pred = ebm.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")

# Klassifikationsbericht mit optionalen Namen je Klasse
labels_sorted = np.unique(np.concatenate([y_train.values, y_test.values]))
target_names = [class_names[i] if class_names and i < len(class_names) else str(i) for i in labels_sorted]
report = classification_report(y_test, y_pred, labels=labels_sorted, target_names=target_names, digits=4)
print(report)

# Metriken speichern
with open(os.path.join(OUTDIR, "ebm_metrics.txt"), "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n\n")
    f.write(report)

# Konfusionsmatrix berechnen und als CSV sichern
cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
cm_df.to_csv(os.path.join(OUTDIR, "ebm_confusion_matrix.csv"))

# Globale Feature-Importance (Top 30) aus dem EBM
global_exp = ebm.explain_global()
names = np.array(global_exp.data()["names"])
scores = np.array(global_exp.data()["scores"])
order = np.argsort(scores)[::-1]
topk = min(30, len(scores))

# Balkendiagramm der wichtigsten Features zeichnen und speichern
plt.figure(figsize=(9, max(6, topk * 0.28)))
plt.barh(names[order][:topk], scores[order][:topk])
plt.xlabel("Importance Score")
plt.ylabel("miRNA")
plt.title("EBM Global Feature Importance (Top 30)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "ebm_feature_importance.png"), dpi=300)
print("Saved: results/ebm_metrics.txt, results/ebm_confusion_matrix.csv, results/ebm_feature_importance.png")
