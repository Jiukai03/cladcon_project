# Tipp: Dieses Skript ist nur zum Testen gedacht.
# Es laedt einen kleinen Testdatensatz und zeigt die Form und die ersten Zeilen.


import pandas as pd

X_test = pd.read_csv('preprocessed_tissue_small/0/test/feature_vectors.csv', header=None)
print("X_test shape:", X_test.shape)
print(X_test.head())
