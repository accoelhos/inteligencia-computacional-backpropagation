"""Executa as 15 configurações e avalia todas as inversões de até três bits."""

import os

# As matrizes são pequenas. Evita sobrecarga e variação da BLAS multithread.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
from itertools import combinations, product
from pathlib import Path

import matplotlib
import numpy as np

from rede import Rede

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RAIZ = Path(__file__).resolve().parent
LARGURAS = (15, 25, 35)
AJUSTES = ((0.1, 0.0), (0.4, 0.0), (0.9, 0.0), (0.1, 0.4), (0.9, 0.4))
DIGITOS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
SEMENTES = range(10)
META = 0.0005
NIVEIS = range(4)
EXEMPLOS = np.array([
    [int(bit) for bit in "0100" + "1101" + "0100" + "0100" + "1110"],
    [int(bit) for bit in "0100" + "1101" + "0100" + "0100" + "0110"],
    [int(bit) for bit in "0100" + "1001" + "0100" + "0100" + "0110"],
])


def ensaios_ruido(padroes, nivel):
    posicoes = list(combinations(range(20), nivel))
    mascaras = np.zeros((len(posicoes), 20), dtype=np.uint8)
    if nivel:
        mascaras[np.arange(len(posicoes))[:, None], np.array(posicoes)] = 1
    entradas = (padroes[:, None, :] ^ mascaras).reshape(-1, 20)
    rotulos = np.repeat(np.arange(len(padroes)), len(posicoes))
    return entradas, rotulos


def matriz_confusao(rotulos, previstos):
    return np.bincount(10 * rotulos + previstos, minlength=100).reshape(10, 10)


def escrever_csv(pasta, nome, cabecalho, linhas):
    with (pasta / nome).open("w", encoding="utf-8", newline="") as arquivo:
        csv.writer(arquivo).writerows([cabecalho, *linhas])


def avaliar_referencias(padroes, conjuntos, pasta):
    dados = []
    for nivel, (entradas, rotulos) in enumerate(conjuntos):
        distancias = np.count_nonzero(entradas[:, None, :] != padroes, axis=2)
        acuracia = np.mean(distancias.argmin(axis=1) == rotulos)
        # Em um nível fixo, cada vetor distinto aceita no máximo um rótulo
        # correto. Cada combinação (entrada, rótulo) ocorre uma única vez.
        distintos = len(np.unique(entradas, axis=0))
        dados.append((nivel, len(rotulos), distintos, acuracia, distintos / len(rotulos)))
    escrever_csv(pasta, "referencias.csv",
                 ("bits", "total", "vetores_distintos", "acuracia_hamming", "teto_por_nivel"),
                 dados)


def gerar_graficos(pasta, resumos, curvas):
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    })
    cores = {15: "#245eb0", 25: "#a05223", 35: "#157665"}
    figura, eixos = plt.subplots(1, 5, figsize=(12, 3.3), sharey=True, layout="constrained")
    for eixo, (taxa, momentum) in zip(eixos, AJUSTES):
        for largura, lr, mc, _, _, _, _, *metricas in resumos:
            if (lr, mc) == (taxa, momentum):
                eixo.plot(NIVEIS, np.array(metricas[::2]) * 100, "-o", markersize=4,
                          label=str(largura), color=cores[largura])
        eixo.set(title=f"lr = {taxa:g} | mc = {momentum:g}", xticks=list(NIVEIS))
        eixo.grid(axis="y", alpha=0.25)
    eixos[0].set_ylabel("Acurácia média (%)")
    eixos[-1].legend(title="Neurônios")
    figura.supxlabel("Bits invertidos")
    figura.savefig(pasta / "acuracia.png", dpi=180)
    plt.close(figura)

    figura, eixos = plt.subplots(1, 5, figsize=(12, 3.3), sharey=True, layout="constrained")
    for eixo, (taxa, momentum) in zip(eixos, AJUSTES):
        for largura in LARGURAS:
            for indice, historico in enumerate(curvas[largura, taxa, momentum]):
                eixo.semilogy(historico, color=cores[largura], alpha=0.35,
                              label=str(largura) if indice == 0 else None)
        eixo.axhline(META, color="#303030", linestyle=":", linewidth=1)
        eixo.set(title=f"lr = {taxa:g} | mc = {momentum:g}")
        eixo.grid(axis="y", alpha=0.25)
    eixos[0].set_ylabel("MSE de treinamento")
    eixos[-1].legend(title="Neurônios")
    figura.supxlabel("Época (cada linha representa uma semente)")
    figura.savefig(pasta / "convergencia.png", dpi=180)
    plt.close(figura)


def executar():
    pasta = RAIZ / "resultados"
    pasta.mkdir(exist_ok=True)
    padroes = np.loadtxt(RAIZ / "dados" / "digitos.txt", dtype=np.uint8).T
    alvos = np.loadtxt(RAIZ / "dados" / "saidas.txt").T
    conjuntos = [ensaios_ruido(padroes, nivel) for nivel in NIVEIS]
    avaliar_referencias(padroes, conjuntos, pasta)
    execucoes, resumos, confusoes, exemplos, historicos = [], [], [], [], []
    curvas = {}
    for largura, (taxa, momentum) in product(LARGURAS, AJUSTES):
        chave = (largura, taxa, momentum)
        curvas[chave] = []
        resultados, matrizes = [], np.zeros((4, 10, 10), dtype=int)
        for semente in SEMENTES:
            rede = Rede(largura, semente)
            historico = rede.treinar(padroes, alvos, taxa, momentum, meta=META)
            curvas[chave].append(historico)
            historicos.extend((*chave, semente, epoca, mse) for epoca, mse in enumerate(historico))
            acuracias = []
            for nivel, (entradas, rotulos) in enumerate(conjuntos):
                previstos = rede.prever(entradas)
                matrizes[nivel] += matriz_confusao(rotulos, previstos)
                acuracias.append(float(np.mean(previstos == rotulos)))
            exemplos.append((*chave, semente, *DIGITOS[rede.prever(EXEMPLOS)]))
            linha = (len(historico) - 1, historico[-1], int(historico[-1] <= META), *acuracias)
            resultados.append(linha)
            execucoes.append((*chave, semente, *linha))
        valores = np.array(resultados)
        resumos.append((*chave, int(valores[:, 2].sum()), valores[:, 0].mean(),
                        valores[:, 0].std(ddof=1), valores[:, 1].mean(),
                        *(metrica for nivel in NIVEIS for metrica in
                          (valores[:, 3 + nivel].mean(), valores[:, 3 + nivel].std(ddof=1)))))
        confusoes.extend((*chave, nivel, DIGITOS[real], DIGITOS[previsto],
                          matrizes[nivel, real, previsto])
                         for nivel, real, previsto in product(NIVEIS, range(10), range(10)))
        print(f"Rede {largura}, lr={taxa:g}, mc={momentum:g} concluída.", flush=True)

    colunas = ("neuronios", "taxa", "momentum")
    escrever_csv(pasta, "execucoes.csv",
                 (*colunas, "semente", "epocas", "mse_final", "atingiu_meta",
                  *(f"acc_{nivel}" for nivel in NIVEIS)), execucoes)
    escrever_csv(pasta, "resumo.csv",
                 (*colunas, "metas_atingidas", "epocas_media", "epocas_dp", "mse_medio",
                  *(f"acc_{nivel}_{tipo}" for nivel in NIVEIS for tipo in ("media", "dp"))), resumos)
    escrever_csv(pasta, "confusoes.csv",
                 (*colunas, "bits", "real", "previsto", "contagem"), confusoes)
    escrever_csv(pasta, "exemplos_pdf.csv",
                 (*colunas, "semente", "previsto_1_bit", "previsto_2_bits", "previsto_3_bits"),
                 exemplos)
    escrever_csv(pasta, "historicos.csv", (*colunas, "semente", "epoca", "mse"), historicos)
    gerar_graficos(pasta, resumos, curvas)


if __name__ == "__main__":
    executar()
