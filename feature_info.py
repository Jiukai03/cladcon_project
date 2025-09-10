import pandas as pd

# lade Feature-Vektoren ohne Header
X = pd.read_csv('preprocessed_full/0/test/feature_vectors.csv', header=None)
print(f"Anzahl Samples: {X.shape[0]}")
print(f"Anzahl Features pro Sample: {X.shape[1]}")

# lade Feature-Namen
with open('preprocessed_full/0/train/feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print(f"Anzahl Feature-Namen: {len(feature_names)}")
print("Beispiel: die ersten 10 Feature-Namen")
for i, name in enumerate(feature_names[:10]):
    print(f"{i+1}: {name}")

# pruefen ob Anzahl passt
if len(feature_names) == X.shape[1]:
    print("\nFeature-Namen und Feature-Anzahl stimmen ueberein ✅")
else:
    print("\nWarnung: Anzahl stimmt nicht ueberein ⚠️")
