"""Rede feed-forward de duas camadas com retropropagação em lote."""

import numpy as np


class Rede:
    def __init__(self, neuronios, semente):
        rng = np.random.default_rng(semente)
        limites = np.sqrt(6 / (20 + neuronios)), np.sqrt(6 / (neuronios + 10))
        self.pesos = [
            rng.uniform(-limites[0], limites[0], (20, neuronios)),
            np.zeros(neuronios),
            rng.uniform(-limites[1], limites[1], (neuronios, 10)),
            np.zeros(10),
        ]

    def propagar(self, entradas):
        w1, b1, w2, b2 = self.pesos
        oculta = np.tanh(entradas @ w1 + b1)
        return oculta, oculta @ w2 + b2

    def prever(self, entradas):
        return self.propagar(entradas)[1].argmax(axis=1)

    def gradientes(self, entradas, oculta, erro):
        delta_saida = 2 * erro / erro.size
        delta_oculta = (delta_saida @ self.pesos[2].T) * (1 - oculta**2)
        return (
            entradas.T @ delta_oculta,
            delta_oculta.sum(axis=0),
            oculta.T @ delta_saida,
            delta_saida.sum(axis=0),
        )

    def treinar(self, entradas, alvos, taxa, momentum, meta=0.0005, max_epocas=10_000):
        passos = [np.zeros_like(peso) for peso in self.pesos]
        historico = []
        for epoca in range(max_epocas + 1):
            oculta, saida = self.propagar(entradas)
            erro = saida - alvos
            mse = float(np.mean(erro**2))
            historico.append(mse)
            if not np.isfinite(mse):
                raise ArithmeticError(f"MSE não finito na época {epoca}")
            if mse <= meta or epoca == max_epocas:
                return historico

            gradientes = self.gradientes(entradas, oculta, erro)
            for peso, passo, gradiente in zip(self.pesos, passos, gradientes):
                passo *= momentum
                passo -= taxa * (1 - momentum) * gradiente
                peso += passo
