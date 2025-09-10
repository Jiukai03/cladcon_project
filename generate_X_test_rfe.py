import pandas as pd

# Pfad Konfiguration, ggf. anpassen
FOLD = 0
BASE_DIR = f"preprocessed_tissue/{FOLD}"
X_TEST_PATH = f"{BASE_DIR}/test/feature_vectors.csv"
FEATURE_NAMES_PATH = f"{BASE_DIR}/feature_names.txt"
SELECTED_FEATURES_PATH = "rfe_selected_tissue_fold0/selected_features.txt"
OUTPUT_PATH = "rfe_selected_tissue_fold0/X_test_rfe.csv"

# 1. lade Testdaten (Feature-Vektoren)
print(f"Lade Testdaten Features: {X_TEST_PATH}")
df_all = pd.read_csv(X_TEST_PATH, header=None)

# 2. lade alle Feature-Namen
with open(FEATURE_NAMES_PATH, "r") as f:
    all_feature_names = [line.strip() for line in f]
df_all.columns = all_feature_names
print(f"Beispiel Feature-Namen: {all_feature_names[:5]}")

# 3. lade die vom RFE ausgewaehlten Features
selected_features = pd.read_csv(SELECTED_FEATURES_PATH, header=None)[0].tolist()
print(f"Anzahl ausgewaehlter Features: {len(selected_features)}, Beispiel: {selected_features[:5]}")

# 4. waehle die passenden Features in der RFE-Reihenfolge
df_selected = df_all[selected_features]

# 5. speichere Ergebnis in Datei
df_selected.to_csv(OUTPUT_PATH, index=False)
print(f"Gespeichert: {OUTPUT_PATH}")
