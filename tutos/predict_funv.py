import numpy as np
import os
# Forcer le backend PyTorch AVANT tout import de deepxde
os.environ['DDE_BACKEND'] = 'pytorch'
import deepxde as dde

# Vérification (doit afficher "pytorch")
print("Backend utilisé :", dde.backend.backend_name)

# ------------------------------------------------------------
# 1. Redéfinir le modèle (identique à l'entraînement)
# ------------------------------------------------------------
# Votre fonction (optionnelle, sert juste à définir la géométrie)
def func(x):
    return x * np.sin(5 * x)

geom = dde.geometry.Interval(-1, 1)
data = dde.data.Function(geom, func, num_train=16, num_test=100)

# Architecture du réseau (doit être STRICTEMENT identique à l'entraînement)
net = dde.nn.FNN([1] + [20]*3 + [1], "tanh", "Glorot uniform")

# Création du modèle et compilation (obligatoire avant restore)
model = dde.Model(data, net)
model.compile("adam", lr=0.001, metrics=["l2 relative error"])

# ------------------------------------------------------------
# 2. Restaurer les poids sauvegardés
# ------------------------------------------------------------
model.restore("funct.ckpt-0.pt")   # Chemin complet du checkpoint

# ------------------------------------------------------------
# 3. Prédire sur de nouveaux points (en 1D)
# ------------------------------------------------------------
# Générer 200 points entre -1 et 1 (format (N,1))
x_new = np.linspace(-1, 1, 200).reshape(-1, 1)
y_pred = model.predict(x_new)

# Sauvegarder les résultats
np.savetxt("predictions.txt", np.hstack([x_new, y_pred]),
           header="x, y_pred", delimiter=" ")
print("Prédictions sauvegardées dans predictions.txt")