Projekt zur Multiklassen-Klassifikation auf Basis von miRNA-Expressionsdaten.
Enthaelt Feature-Selektion (RFE), Training mit CNN sowie Erklaerbarkeit mit SHAP und EBM.

extract_features_rfe.py
Wählt wichtige Features mit RandomForest + RFE aus Trainingsdaten.
Erzeugt selected_features.txt, X_train_rfe.csv

`python3 tool/extract_features_rfe.py
`

generate_X_test_rfe.py
Nimmt die gewählten Features und filtert damit die Testdaten.
Erzeugt X_test_rfe.csv

`python3 tool/generate_X_test_rfe.py
`

model_summary.py
Lädt gespeichertes Modell (.h5) und zeigt die Struktur (model.summary()).

`python3 tool/model_summary.py
`

explain_cladcon.py
SHAP-Erklärung: erzeugt summary plots pro Klasse.

`python3 tool/explain_cladcon1.py
`

run_ebm.py
Trainiert ein interpretable Modell (EBM) und speichert Metriken, Konfusionsmatrix, Feature-Importance.

`python3 run_ebm.py
`


visualization.py
Zeichnet eine normalisierte Konfusionsmatrix aus true/pred CSV-Ergebnissen.

`python3 visualization.py
`