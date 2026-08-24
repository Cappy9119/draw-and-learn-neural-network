"""
Disegna e Impara
-----------------
Piccola applicazione per disegnare cifre a mano (0-9) su una griglia 28x28
in bianco e nero, far provare alla rete neurale a indovinare la cifra, e
correggerla dicendole qual era la cifra giusta. Ogni correzione fa un
passo di discesa del gradiente (backward pass) e salva i pesi su disco,
cosi' il progresso non si perde chiudendo il programma.
"""

import tkinter as tk
import numpy as np
from rete import ReteNeurale

DIM_GRIGLIA = 28          # 28x28 pixel, come le immagini che la rete si aspetta
DIM_CELLA = 16             # dimensione in pixel di ogni cella sullo schermo
PERCORSO_PESI = "pesi.npz"


class AppDisegnaEImpara:
    def __init__(self):
        self.rete = ReteNeurale(dim_input=784, dim_hidden=16, dim_output=10)
        pesi_caricati = self.rete.carica_pesi(PERCORSO_PESI)

        self.pixels = np.zeros((DIM_GRIGLIA, DIM_GRIGLIA))
        self.predizione_corrente = None
        self.esempi_visti = 0
        self.esempi_corretti = 0

        self.root = tk.Tk()
        self.root.title("Disegna e Impara - Riconoscimento cifre")

        # --- Area di disegno ---
        lato_canvas = DIM_GRIGLIA * DIM_CELLA
        self.canvas = tk.Canvas(self.root, width=lato_canvas, height=lato_canvas,
                                 bg="white", cursor="pencil")
        self.canvas.grid(row=0, column=0, columnspan=5, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.disegna)
        self.canvas.bind("<B1-Motion>", self.disegna)

        # disegniamo i rettangoli della griglia una volta sola, poi li ricoloriamo
        self.rettangoli = [[None] * DIM_GRIGLIA for _ in range(DIM_GRIGLIA)]
        for riga in range(DIM_GRIGLIA):
            for colonna in range(DIM_GRIGLIA):
                x0, y0 = colonna * DIM_CELLA, riga * DIM_CELLA
                x1, y1 = x0 + DIM_CELLA, y0 + DIM_CELLA
                rid = self.canvas.create_rectangle(x0, y0, x1, y1,
                                                    fill="white", outline="#e0e0e0")
                self.rettangoli[riga][colonna] = rid

        # --- Pulsanti principali ---
        self.bottone_prevedi = tk.Button(self.root, text="Prevedi (Invio)",
                                          command=self.prevedi, font=("Arial", 12))
        self.bottone_prevedi.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5)

        self.bottone_pulisci = tk.Button(self.root, text="Pulisci tela",
                                          command=self.pulisci, font=("Arial", 12))
        self.bottone_pulisci.grid(row=1, column=2, columnspan=3, sticky="ew", padx=5)

        self.root.bind("<Return>", lambda evento: self.prevedi())

        # --- Etichetta con l'esito della predizione ---
        self.etichetta_risultato = tk.Label(self.root, text="Disegna una cifra e premi Prevedi",
                                             font=("Arial", 14), pady=10)
        self.etichetta_risultato.grid(row=2, column=0, columnspan=5)

        # --- Pulsanti di correzione 0-9 (per dire alla rete qual era la cifra vera) ---
        self.frame_correzione = tk.Frame(self.root)
        self.frame_correzione.grid(row=3, column=0, columnspan=5, pady=5)
        self.bottoni_cifre = []
        for cifra in range(10):
            b = tk.Button(self.frame_correzione, text=str(cifra), width=3,
                           font=("Arial", 12),
                           command=lambda c=cifra: self.correggi(c),
                           state="disabled")
            b.grid(row=0, column=cifra, padx=2)
            self.bottoni_cifre.append(b)

        # --- Statistiche ---
        stato_pesi = "pesi precedenti caricati" if pesi_caricati else "pesi nuovi (casuali)"
        self.etichetta_statistiche = tk.Label(
            self.root, text=f"Esempi visti: 0   Corretti: 0   ({stato_pesi})",
            font=("Arial", 10), fg="gray")
        self.etichetta_statistiche.grid(row=4, column=0, columnspan=5, pady=5)

    # ------------------------------------------------------------------
    def disegna(self, evento):
        colonna = evento.x // DIM_CELLA
        riga = evento.y // DIM_CELLA
        if 0 <= riga < DIM_GRIGLIA and 0 <= colonna < DIM_GRIGLIA:
            if self.pixels[riga, colonna] == 0:
                self.pixels[riga, colonna] = 1
                self.canvas.itemconfig(self.rettangoli[riga][colonna], fill="black")

    def pulisci(self):
        self.pixels[:, :] = 0
        for riga in range(DIM_GRIGLIA):
            for colonna in range(DIM_GRIGLIA):
                self.canvas.itemconfig(self.rettangoli[riga][colonna], fill="white")
        self.etichetta_risultato.config(text="Disegna una cifra e premi Prevedi")
        self._abilita_bottoni_cifre(False)

    # ------------------------------------------------------------------
    def prevedi(self):
        if self.pixels.sum() == 0:
            self.etichetta_risultato.config(text="Disegna prima qualcosa!")
            return

        x = self.pixels.flatten()  # da 28x28 a un vettore di 784 elementi
        output = self.rete.forward(x)
        self.predizione_corrente = int(np.argmax(output))
        confidenza = output[self.predizione_corrente] * 100

        self.etichetta_risultato.config(
            text=f"La rete pensa che sia: {self.predizione_corrente}  "
                 f"(sicurezza {confidenza:.1f}%)  -- clicca la cifra corretta qui sotto")
        self._abilita_bottoni_cifre(True)

    def correggi(self, cifra_vera):
        x = self.pixels.flatten()
        y_onehot = np.zeros(10)
        y_onehot[cifra_vera] = 1.0

        era_corretta = (cifra_vera == self.predizione_corrente)
        self.rete.backward(y_onehot, eta=0.5)
        self.rete.salva_pesi(PERCORSO_PESI)

        self.esempi_visti += 1
        if era_corretta:
            self.esempi_corretti += 1

        percentuale = (self.esempi_corretti / self.esempi_visti) * 100
        self.etichetta_statistiche.config(
            text=f"Esempi visti: {self.esempi_visti}   "
                 f"Corretti: {self.esempi_corretti} ({percentuale:.0f}%)   pesi salvati")

        esito = "Giusto!" if era_corretta else f"Sbagliato (era {cifra_vera}), pesi aggiornati"
        self.etichetta_risultato.config(text=esito)
        self._abilita_bottoni_cifre(False)

        self.root.after(600, self.pulisci)  # pulisce la tela dopo una breve pausa

    def _abilita_bottoni_cifre(self, abilitati):
        stato = "normal" if abilitati else "disabled"
        for b in self.bottoni_cifre:
            b.config(state=stato)

    # ------------------------------------------------------------------
    def avvia(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = AppDisegnaEImpara()
    app.avvia()
