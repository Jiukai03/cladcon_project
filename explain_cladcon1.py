#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Erklaerung des CLADCON Multi-Klassen Modells mit SHAP.
Erzeugt summary plots und waterfall plots.

Tipps:
- explain_cladcon.py: benutzt 100 zufaellige Samples und macht nur summary plots.
- explain_cladcon1.py: benutzt 10 erste Samples und macht summary + waterfall plots.
- Fuer schnelle Uebersicht: besser explain_cladcon.py.
- Fuer detaillierte Analyse pro Sample: besser explain_cladcon1.py.

"""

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
CLASSES_TO_EXPLAIN = list(range(14))   # erklaert Klassen 0-13
NUM_SAMPLES        = 10                # nur die ersten 10 Samples erklaeren
NSAMPLES_KERNEL    = 100               # Anzahl der SHAP-Samples
TOP_FEATURES_PLOT  = 30                # wie viele Features im summary_plot angezeigt werden

# -------------------- Modell laden --------------------
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Modell geladen, output_shape:", model.output_shape)

# -------------------- Features und Testdaten laden --------------------
feature_names = pd.read_csv(FEATURE_PATH, header=None)[0].tolist()
X_test_df     = pd.read_csv(DATA_PATH)
X_test        = X_test_df.values.astype("float32")

# -------------------- Auswahl der zu erklaerenden Samples --------------------
X_explain = X_test[:NUM_SAMPLES]
print(f"Samples fuer Erklaerung: {X_explain.shape[0]}")

# -------------------- Hintergrunddaten --------------------
background = X_explain[:min(50, len(X_explain))]
print("background shape:", background.shape)

# -------------------- Hauptschleife: jede Klasse erklaeren --------------------
for cls in CLASSES_TO_EXPLAIN:
    print(f"\nErklaere Klasse {cls} ...")

    # -- Vorhersagefunktion: gibt nur Wahrscheinlichkeit fuer eine Klasse --
    def model_predict(arr_2d):
        arr_2d = np.asarray(arr_2d, dtype="float32")
        arr_4d = arr_2d.reshape(-1, 1, 100, 1)
        prob   = model.predict(arr_4d, verbose=0)  # (N, n_classes)
        return prob[:, cls]

    # -- Explainer und SHAP Werte berechnen --
    explainer = shap.KernelExplainer(model_predict, background)
    shap_values = explainer.shap_values(X_explain, nsamples=NSAMPLES_KERNEL)  # (N, n_features)
    print("shap_values shape:", np.shape(shap_values))

    # -- summary plot --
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

    # -- waterfall plots fuer die ersten 3 Samples --
    expected = explainer.expected_value
    # expected ist meist ein Skalar bei KernelExplainer
    for i in range(min(3, X_explain.shape[0])):
        shap.plots._waterfall.waterfall_legacy(
            expected,
            shap_values[i],
            feature_names=feature_names,
            max_display=20,
            show=False
        )
        plt.title(f"Waterfall – Sample {i}, Klasse {cls}")
        plt.tight_layout()
        save_path = f"{OUTPUT_DIR}/waterfall_sample{i}_class{cls}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Plot gespeichert: {save_path}")

print("\nFertig! Alle Bilder im Ordner:", OUTPUT_DIR)
