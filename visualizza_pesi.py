"""
Visualizza Pesi
----------------
Carica i pesi salvati dalla rete e mostra i pesi del primo strato (W1)
come immagini 28x28 -- ogni neurone hidden ha 784 pesi, uno per pixel,
che possiamo ridisegnare nella stessa forma dell'immagine originale.
"""

import numpy as np
import matplotlib.pyplot as plt

PERCORSO_PESI = "pesi.npz"  # cambia il percorso se il file e' altrove

dati = np.load(PERCORSO_PESI)
W1 = dati["W1"]  # forma (16, 784): un neurone per riga

numero_neuroni = W1.shape[0]
colonne = 4
righe = int(np.ceil(numero_neuroni / colonne))

fig, assi = plt.subplots(righe, colonne, figsize=(8, 8))
assi = assi.flatten()

for i in range(numero_neuroni):
    immagine_pesi = W1[i].reshape(28, 28)  # da vettore 784 a griglia 28x28
    assi[i].imshow(immagine_pesi, cmap="coolwarm")
    assi[i].set_title(f"neurone {i}", fontsize=9)
    assi[i].axis("off")

# spegne eventuali riquadri vuoti se i neuroni non riempiono la griglia
for i in range(numero_neuroni, len(assi)):
    assi[i].axis("off")

fig.suptitle("Pesi del primo strato (W1), un'immagine per neurone hidden")
plt.tight_layout()
plt.show()
