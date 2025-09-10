import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

def main():
    # Trainingsdaten einlesen
    print("Trainingsdaten werden geladen...")
    feature_file = 'preprocessed_tissue/0/train/feature_vectors.csv'
    label_file = 'preprocessed_tissue/0/train/labels.txt'
    col_names_file = 'preprocessed_tissue/0/feature_names.txt'

    col_names = pd.read_csv(col_names_file, sep="\t", header=None)[0].tolist()
    X_train = pd.read_csv(feature_file, names=col_names, header=None)
    y_train = pd.read_csv(label_file, names=['label']).values.ravel()

    # RFE mit RandomForest ausfuehren, 100 beste Features waehlen
    print("Starte RFE + RandomForest, wähle die besten 100 Features...")
    model_tree = RandomForestClassifier(random_state=42, n_estimators=10, max_depth=20)
    sel_rfe_tree = RFE(estimator=model_tree, n_features_to_select=100, step=50, verbose=1)

    X_train_rfe = sel_rfe_tree.fit_transform(X_train, y_train)

    # ausgewaehlte Feature-Namen holen
    selected_indices = sel_rfe_tree.get_support(indices=True)
    selected_feature_names = [col_names[i] for i in selected_indices]

    # Ergebnisse speichern
    output_dir = "rfe_selected_tissue_fold0"
    os.makedirs(output_dir, exist_ok=True)

    pd.Series(selected_feature_names).to_csv(os.path.join(output_dir, "selected_features.txt"), index=False, header=False)
    pd.DataFrame(X_train_rfe, columns=selected_feature_names).to_csv(os.path.join(output_dir, "X_train_rfe.csv"), index=False)

    print(f"Speichern fertig, Features im Ordner: {output_dir}")

if __name__ == '__main__':
    main()
