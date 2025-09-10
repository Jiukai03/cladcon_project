from tensorflow.keras.models import load_model

# lade das trainierte Modell und zeige die Architektur
model = load_model("cladcon_classifier.h5", compile=False)
model.summary()
