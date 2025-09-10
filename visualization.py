import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ———— Konfiguration ————
# Pfad zu den Ergebnisdaten anpassen
csv_path = r"C:\Users\jiuka\Desktop\cladcon_model-FC8F\results\full_0_results.csv"

# Falls es sich um die full Aufgabe handelt, gibt es Labels 0–18.
# Hier nehmen wir die Labels direkt aus den echten Werten.
# ———— Daten laden ————
df = pd.read_csv(csv_path)
y_true = df['true']   # echte Labels
y_pred = df['pred']   # vorhergesagte Labels

# ———— Label-Liste vorbereiten ————
# sorgt dafuer, dass Achsen uebereinstimmen
labels = sorted(df['true'].unique())

# ———— Konfusionsmatrix berechnen ————
cm = confusion_matrix(y_true, y_pred, labels=labels)

# ———— Zeilenweise normalisieren ————
# jede Zeile wird durch die Summe der Zeile geteilt
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

# ———— Plot erstellen ————
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)

# Achsen und Tick-Labels setzen
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels, rotation=90)
ax.set_yticklabels(labels)

# Achsenbeschriftungen
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title('Normalisierte Konfusionsmatrix (0–1 Bereich)')

# Werte in die Felder schreiben
for i in range(len(labels)):
    for j in range(len(labels)):
        txt = f"{cm_norm[i, j]:.2f}"
        color = 'white' if cm_norm[i, j] > 0.5 else 'black'
        ax.text(j, i, txt, ha='center', va='center', color=color)

# Farbleiste rechts
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Anteil')

plt.tight_layout()
plt.show()
