#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Erklärung des CLADCON Modells (tissue Aufgabe) mit SHAP Werten
und Ausgabe von summary_plot.

Kompatibel mit Multi-Klassen CNN, behandelt Formate automatisch.

"""

# -------------------- Importe --------------------
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import shap
import matplotlib.pyplot as plt

# -------------------- Pfade (anpassen falls noetig) --------------------
MODEL_PATH   = "model/25651225616128500tissue1_classifier_trained.h5"
FEATURE_PATH = "rfe_selected_tissue_fold0/selected_features.txt"
DATA_PATH    = "rfe_selected_tissue_fold0/X_test_rfe.csv"
OUTPUT_DIR   = "shap_outputs/all_classes"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- Parameter --------------------
CLASSES_TO_EXPLAIN = list(range(14))   # erklaert Klassen 0-13; fuer Teilmenge z.B. [0,3,7]
NUM_SAMPLES        = 100               # wie viele Test-Samples pro Klasse (<= Testmenge)
NSAMPLES_KERNEL    = 100               # Anzahl Samples fuer KernelExplainer (mehr = genauer, langsamer)
TOP_FEATURES_PLOT  = 30                # wie viele Features im summary_plot angezeigt werden

# -------------------- Modell laden --------------------
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Modell geladen, output_shape:", model.output_shape)  # z.B. (None, 14)

# -------------------- Features + Testdaten laden --------------------
feature_names     = pd.read_csv(FEATURE_PATH, header=None)[0].tolist()          # len==100
X_test_df         = pd.read_csv(DATA_PATH)                                      # (N,100)
X_test            = X_test_df.values.astype("float32")
print("Testdaten shape:", X_test.shape)  # (N_samples, 100)

# -------------------- Auswahl der zu erklaerenden Samples --------------------
if NUM_SAMPLES >= len(X_test):
    X_explain = X_test
else:
    np.random.seed(42)
    idx = np.random.choice(len(X_test), NUM_SAMPLES, replace=False)
    X_explain = X_test[idx]
print(f"Samples fuer Erklaerung: {X_explain.shape[0]}")

# -------------------- Hintergrunddaten fuer KernelExplainer --------------------
background = X_explain[:50]             # 50 Samples als Hintergrund
print("background shape:", background.shape)

# -------------------- Schleife fuer jede Klasse --------------------
for cls in CLASSES_TO_EXPLAIN:
    print(f"\nErklaere Klasse {cls} ...")

    # --- Vorhersagefunktion: gibt nur Wahrscheinlichkeit fuer eine Klasse zurueck ---
    def model_predict(arr_2d):
        """arr_2d: (N, 100) -> gibt (N,) Wahrscheinlichkeiten"""
        arr_2d = np.asarray(arr_2d, dtype="float32")
        arr_4d = arr_2d.reshape(-1, 1, 100, 1)          # (N,1,100,1) fuer CNN
        prob   = model.predict(arr_4d, verbose=0)       # (N, 14)
        return prob[:, cls]

    # --- Explainer erstellen ---
    explainer = shap.KernelExplainer(model_predict, background)
    shap_values = explainer.shap_values(
        X_explain, nsamples=NSAMPLES_KERNEL
    )  # Ergebnis (N_samples, 100)
    shap_values = np.array(shap_values)

    print("shap_values shape:", shap_values.shape)

    # --- summary_plot erzeugen ---
    shap.summary_plot(
        shap_values,
        X_explain,
        feature_names=feature_names,
        max_display=TOP_FEATURES_PLOT,
        show=False
    )
    plt.title(f"SHAP Summary – Klasse {cls}")
    plt.tight_layout()
    save_path = f"{OUTPUT_DIR}/summary_class{cls}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print("Plot gespeichert:", save_path)

print("\nFertig! Alle Bilder im Ordner:", OUTPUT_DIR)
