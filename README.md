# Reconhecimento de dígitos com retropropagação

Trabalho de Inteligência Computacional do CEFET. O experimento compara as redes feed-forward 20–15–10, 20–25–10 e 20–35–10 descritas no PDF de apoio. A propagação, a retropropagação e a atualização de pesos por descida do gradiente com momentum são implementadas em Python com NumPy.

O [relatório em PDF](relatorio_backpropagation.pdf) apresenta o método, as 15 configurações, os gráficos e a análise crítica dos resultados. A implementação da rede está em [rede.py](rede.py) e o protocolo experimental, em [experimentos.py](experimentos.py).

## Executar

Na pasta do repositório, com Python 3.12:

```powershell
python -m pip install -r requirements.txt
python experimentos.py
```

O script recria os CSVs e gráficos em [resultados](resultados). São dez inicializações por configuração, com sementes de 0 a 9. As taxas de aprendizagem e os valores de momentum correspondem aos cinco pares mostrados no PDF.

## Dados de entrada e saídas esperadas

- [dados/digitos.txt](dados/digitos.txt) guarda a matriz 20 × 10 de entrada. Cada coluna contém os 20 pixels de um dígito, lidos linha a linha na grade 5 × 4.
- [dados/saidas.txt](dados/saidas.txt) guarda a matriz 10 × 10 de saídas esperadas. A coluna de cada dígito tem valor 1 na posição da classe correta e 0 nas demais.

Nos dois arquivos, as colunas seguem a ordem 1, 2, …, 9, 0. O Python carrega as duas matrizes diretamente dos arquivos de texto.

## Resultados

| Arquivo | Conteúdo |
| --- | --- |
| [resumo.csv](resultados/resumo.csv) | Médias, desvios-padrão e contagem de metas atingidas por configuração |
| [execucoes.csv](resultados/execucoes.csv) | Épocas, MSE final e acurácia de cada uma das 150 execuções |
| [historicos.csv](resultados/historicos.csv) | MSE em cada época, incluindo a época zero |
| [confusoes.csv](resultados/confusoes.csv) | Contagens por dígito real e previsto, somadas nas dez sementes de cada configuração |
| [exemplos_pdf.csv](resultados/exemplos_pdf.csv) | Previsões para os três exemplos do dígito 1 mostrados no PDF |
| [referencias.csv](resultados/referencias.csv) | Comparação com o vizinho mais próximo por Hamming e teto teórico por nível |
| [convergencia.png](resultados/convergencia.png) e [acuracia.png](resultados/acuracia.png) | Curvas de treinamento e desempenho por número de bits invertidos |

Nos CSVs, a acurácia vai de 0 a 1. Os níveis de 0, 1, 2 e 3 bits têm 10, 200, 1.900 e 11.400 pares entrada–rótulo por execução. O nível zero mede o reconhecimento dos próprios padrões de treino. A atualização de parâmetros segue a convenção documentada para [TRAINGDM](https://www.mathworks.com/help/deeplearning/ref/traingdm.html).
