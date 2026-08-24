import numpy as np
import os


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def derivata_sigmoide(a):
    return a * (1 - a)


def softmax(z):
    esp = np.exp(z - np.max(z))  # sottraiamo il massimo per stabilita' numerica
    return esp / np.sum(esp)


class ReteNeurale:
    def __init__(self, dim_input=784, dim_hidden=16, dim_output=10):
        # Pesi iniziali piccoli e casuali (mai zero, altrimenti tutti i neuroni
        # imparerebbero la stessa identica cosa)
        self.W1 = np.random.randn(dim_hidden, dim_input) * 0.1
        self.b1 = np.zeros(dim_hidden)
        self.W2 = np.random.randn(dim_output, dim_hidden) * 0.1
        self.b2 = np.zeros(dim_output)

    def forward(self, x):
        self.x = x
        self.z1 = self.W1 @ x + self.b1
        self.a1 = sigmoide(self.z1)
        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = softmax(self.z2)
        return self.a2

    def backward(self, y_onehot, eta=0.5):
        errore2 = self.a2 - y_onehot
        dL_dW2 = np.outer(errore2, self.a1)
        dL_db2 = errore2

        errore1 = (self.W2.T @ errore2) * derivata_sigmoide(self.a1)
        dL_dW1 = np.outer(errore1, self.x)
        dL_db1 = errore1

        self.W2 -= eta * dL_dW2
        self.b2 -= eta * dL_db2
        self.W1 -= eta * dL_dW1
        self.b1 -= eta * dL_db1

    def salva_pesi(self, percorso="pesi.npz"):
        np.savez(percorso, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def carica_pesi(self, percorso="pesi.npz"):
        if os.path.exists(percorso):
            dati = np.load(percorso)
            self.W1 = dati["W1"]
            self.b1 = dati["b1"]
            self.W2 = dati["W2"]
            self.b2 = dati["b2"]
            return True
        return False
