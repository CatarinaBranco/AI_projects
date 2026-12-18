# =============================================================================
# FUNDAMENTOS MATEMÁTICOS EM INTELIGÊNCIA ARTIFICIAL
# =============================================================================
# Data: Dezembro de 2026
#
#
#
# %% IMPORTAÇÕES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    ParameterGrid,
)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_predict

from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    log_loss
)
from xgboost import XGBClassifier
print("Versão do Python: 3.13.9")
print("Versão do NumPy: 2.3.5")
print("Versão do pandas: 2.3.3")
print("Versão do Matplotlib: 3.10.6")
print("Versão do scikit-learn: 1.7.2")

# %% CONFIGURAÇÃO E PARÂMETROS
SEED = 1


def rng_for(stream_id):
    # Para garantir reprodutibilidade com a seed, cada processo usa um fluxo independente
    return np.random.default_rng(np.random.SeedSequence([SEED, stream_id]))

# %% GERAÇÃO DOS DADOS

n = 1000 # Gerar 1000 observações

# Variáveis de entrada
prompt_tokens = rng_for(1).integers(50, 2001, size=n) # Para garantir reprodutibilidade com a seed
response_tokens = rng_for(2).integers(20, 801, size=n) # Para garantir reprodutibilidade com a seed
uncertainty = rng_for(3).beta(2, 3, size=n) # Para garantir reprodutibilidade com a seed; gera valores entre 0 e 1 com uma distribuição beta
# Nesta distribuição, α=2 e β=3; por isso, valores abaixo de 0,5 são mais frequentes
source_coverage = rng_for(4).beta(5, 2, size=n) # Para garantir reprodutibilidade com a seed
concurrent_requests = rng_for(5).poisson(8, size=n) # Para garantir reprodutibilidade com a seed; média teórica de 8
task_type = rng_for(6).choice(
    ["qa", "summarization", "code", "creative"],
    size=n,
    p=[0.35, 0.25, 0.25, 0.15],
) # Para garantir reprodutibilidade com a seed

# A latência cresce com os tamanhos e a carga,
# inclui um efeito não linear e ruído aleatório
latency_s = np.maximum(
    0.1, # Latência mínima de 0,1 segundos, mesmo se o ruído for negativo
    0.6 # Latência base antes dos efeitos das variáveis de entrada
    + 0.0012 * prompt_tokens # Cada token adicional no pedido aumenta a latência em 0,0012s
    + 0.0020 * response_tokens # Cada token adicional na resposta aumenta a latência em 0,0020s
    + 0.05 * concurrent_requests # Cada pedido simultâneo aumenta a latência em 0,05s
    + 0.45 * (uncertainty > 0.7) # Se uncertainty > 0,7, a latência aumenta em 0,45s
    + 0.00000025 * prompt_tokens * response_tokens # A interação entre tokens do pedido e da resposta aumenta a latência
    + rng_for(7).normal(0.0, 0.35, size=n), # Ruído aleatório com média 0 e desvio-padrão de 0,35s
)

# A z_review depende da incerteza, da cobertura de fontes,
# da categoria do pedido e de uma interação entre incerteza e cobertura
z_review = (
    -3.6
    + 3.8 * uncertainty # Maior incerteza aumenta z_review
    + 2.5 * (1.0 - source_coverage) # Maior cobertura das fontes reduz z_review
    + 3.0 * uncertainty * (1.0 - source_coverage) # O efeito da incerteza é maior quando a cobertura é menor
    + 0.6 * (task_type == "code") # A categoria code aumenta z_review em 0,6
    + 0.25 * (task_type == "creative") # A categoria creative aumenta z_review em 0,25
)

# z_review é transformado numa probabilidade pela função logística, que converte
# qualquer valor real num valor entre 0 e 1
prob_review = 1.0 / (1.0 + np.exp(-z_review))

needs_review = rng_for(8).binomial(1, prob_review, size=n) # Para garantir reprodutibilidade com a seed

# dados é o DataFrame com os dados simulados
dados = pd.DataFrame(
    {
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "uncertainty": uncertainty,
        "source_coverage": source_coverage,
        "concurrent_requests": concurrent_requests,
        "task_type": pd.Categorical(
            task_type,
            categories=["qa", "summarization", "code", "creative"],
        ),
        "latency_s": latency_s,
        "needs_review": needs_review,
    }
)

# A prevalência é a proporção de casos positivos num conjunto de dados
# A classe positiva é 1 e representa os pedidos que necessitam de revisão
# Como needs_review é binária, a sua média corresponde à prevalência da classe positiva
contagem_classes = dados["needs_review"].value_counts().sort_index()

# Percentagem de observações em cada classe
percentagem_classes = dados["needs_review"].value_counts(
    normalize=True
).sort_index() * 100

# prevalência da classe positiva
prevalencia_positiva = dados["needs_review"].mean()

print(f"Número de pedidos por classe: {contagem_classes.to_dict()}")
print("\nPercentagem de observações por classe:")
print(percentagem_classes.round(1))

print(f"\nPrevalência da classe positiva: {prevalencia_positiva:.1%}")


# %% 1. CARACTERIZAÇÃO E ANÁLISE EXPLORATÓRIA DOS DADOS

### Número e percentagem de chamadas em cada classe
# Já calculado acima
print("\nDistribuição das classes de revisão:")
print(contagem_classes.round(2))

# Distribuição dos tipos de tarefa
# Número e percentagem de chamadas em cada tipo de tarefa
distribuicao_tarefas = pd.DataFrame({"Número de chamadas": dados["task_type"].value_counts().sort_index(), "Percentagem (%)": dados["task_type"].value_counts(normalize=True).sort_index() * 100})
print("\nDistribuição dos tipos de tarefa:")
print(distribuicao_tarefas.round(2))

# Número de chamadas de cada tipo encaminhadas ou não para revisão
tarefa_revisao = pd.crosstab(dados["task_type"],dados["needs_review"])
print("\nNúmero de chamadas por tipo de tarefa e classe de revisão:", tarefa_revisao)

# Percentagem de cada classe dentro de cada tipo de tarefa
tarefa_revisao_percentagem = pd.crosstab(dados["task_type"],dados["needs_review"],normalize="index") * 100
print("\nPercentagem de cada classe dentro de cada tipo de tarefa:")
print(tarefa_revisao_percentagem.round(2))

### Localização e dispersão da latência
latencia = dados["latency_s"] # Selecionar a latência do DataFrame simulado

# Quartis e intervalo interquartil
q1 = latencia.quantile(0.25) # Primeiro quartil: 25% dos valores situam-se abaixo deste valor
q3 = latencia.quantile(0.75) # Terceiro quartil: 75% dos valores situam-se abaixo deste valor
iqr = q3 - q1 # Intervalo interquartil, usado na identificação de possíveis valores extremos

# Variância e desvio-padrão amostrais
# ddof=1 usa o divisor n-1 para a variância e o desvio-padrão amostrais
resumo_latencia = pd.Series({
    "Número de observações": latencia.count(),
    "Média (s)": latencia.mean(),
    "Mediana (s)": latencia.median(),
    "Variância amostral (s²)": latencia.var(ddof=1),
    "Desvio-padrão amostral (s)": latencia.std(ddof=1),
    "Mínimo (s)": latencia.min(),
    "1.º quartil (s)": q1,
    "3.º quartil (s)": q3,
    "Intervalo interquartil (s)": iqr,
    "Máximo (s)": latencia.max()
})

# Imprimir o resumo estatístico da latência com três casas decimais
print("\nResumo estatístico da latência:")
print(resumo_latencia.round(3))

### Deteção de possíveis valores extremos pelo método IQR (1,5 × IQR)
# Os limites situam-se 1,5 IQR abaixo de Q1 e acima de Q3
limite_inferior = q1 - 1.5 * iqr # Limite inferior
limite_superior = q3 + 1.5 * iqr # Limite superior

possiveis_extremos = dados[
    (dados["latency_s"] < limite_inferior) |
    (dados["latency_s"] > limite_superior)]
print(f"Limite inferior: {limite_inferior:.3f} s")
print(f"Limite superior: {limite_superior:.3f} s")
print(f"Número de observações de latencia extremas: {len(possiveis_extremos)}")

# Mostrar as características das chamadas identificadas como possíveis valores extremos, incluindo latência, incerteza, cobertura de fontes e tipo de tarefa
# há apenas 1 observação 
print(possiveis_extremos.to_string(index=False))

# Gráfico da distribuição das classes, tipos de tarefa, latência e possíveis valores extremos
fig, ax = plt.subplots(1, 4, figsize=(10, 2.5))
# A — Proporção das classes
dados["needs_review"].value_counts(normalize=True).sort_index().mul(100).plot.bar(ax=ax[0])
ax[0].set(xlabel="Classe", ylabel="Proporção (%)", title="A")
# B — Proporção dos tipos de tarefa
dados["task_type"].value_counts(normalize=True).sort_index().mul(100).plot.bar(ax=ax[1])
ax[1].set(xlabel="Tipo de tarefa", ylabel="Proporção (%)", title="B")
# C — Distribuição da latência
ax[2].hist(dados["latency_s"], bins=20, edgecolor="white")
ax[2].set(xlabel="Latência (s)", ylabel="Frequência", title="C")
# D — Dispersão e possíveis valores extremos
ax[3].boxplot(latencia)
ax[3].set(ylabel="Latência (s)", xticks=[], title="D")

# Adicionar rótulos aos quartis e ao mínimo/máximo no boxplot
# Identificação do mínimo, dos quartis e do máximo no boxplot, com 3 casas decimais e substituindo o ponto decimal por vírgula
quartis = latencia.quantile([0.25, 0.50, 0.75])
estatisticas_boxplot = [
    ("Mín.", latencia.min()),
    ("Q1", quartis.loc[0.25]),
    ("Mediana", quartis.loc[0.50]),
    ("Q3", quartis.loc[0.75]),
    ("Máx.", latencia.max()),]

for nome, valor in estatisticas_boxplot:
    rotulo = f"{nome}: {valor:.3f}".replace(".", ",")
    ax[3].text(1.25, valor, rotulo, va="center", fontsize=7)

# Ajustar os limites do eixo x do boxplot para melhor visualização
ax[3].set_xlim(0.5, 1.95)
plt.tight_layout()
plt.show()

### Verificação de possível associação entre preditores
# Apresentada em anexo no relatório
# A correlação de Pearson avalia associações lineares entre preditores quantitativos
# Valores de r próximos de 0 sugerem ausência de associação linear, mas não provam independência

# Excluir as variáveis de resposta para manter apenas os preditores
preditores = dados.drop(columns=["latency_s", "needs_review"])

# Calcular apenas entre os preditores numéricos e arredondar a três casas decimais
print("\nCorrelações de Pearson entre preditores numéricos:", preditores.corr(numeric_only=True).round(3))

# Comparar as médias dos preditores quantitativos entre tipos de tarefa
# Diferenças podem indicar associação com task_type, mas não justificam, por si só, uma interação no modelo
# Médias dos preditores quantitativos por tipo de tarefa
print(preditores.groupby("task_type", observed=True).mean().round(3))

print("\nResumo da análise exploratória dos dados concluído.")
# %% 2. REGRESSÃO LINEAR PARA PREVISÃO DA LATÊNCIA

# Variáveis adicionais para o modelo de regressão linear
# Criar uma variável de interação entre prompt_tokens e response_tokens
dados["tokens_interaction"] = (
    dados["prompt_tokens"] * dados["response_tokens"]
)

# Criar uma variável binária que indica se a incerteza é elevada (maior que 0,7)
# True = 1
# False = 0
dados["high_uncertainty"] = (
    dados["uncertainty"] > 0.7
).astype(int)

# Partição treino/teste de 80%/20%, estratificada por needs_review
idx_train, idx_test = train_test_split(
    dados.index,
    test_size=0.20, # 20% teste
    stratify=dados["needs_review"], # estratificação por needs_review mantendo a proporção de observações em cada classe
    random_state=SEED # Para garantir reprodutibilidade com a seed
)

# Criar os conjuntos de treino e teste a partir dos índices selecionados
# As cópias independentes evitam alterações acidentais aos dados gerados
dados_train = dados.loc[idx_train].copy()
dados_test = dados.loc[idx_test].copy()

# Validação cruzada estratificada, aplicada apenas ao conjunto de treino
# A divisão inicial separa 800 observações para treino e 200 para teste
# O conjunto de teste não é usado durante o ajuste, a validação cruzada nem a escolha do modelo
# A validação cruzada utiliza cinco folds de 160 observações, estratificados por needs_review
# Embora a variável resposta seja contínua (latency_s), a estratificação preserva aproximadamente
# a proporção de observações com e sem necessidade de revisão em cada fold
# Em cada iteração, quatro folds (640 observações) são usados para ajustar o modelo e o fold
# restante (160 observações) é usado para avaliar o desempenho. Cada fold é usado uma vez para validação
# Esta separação evita fuga de dados: as observações usadas para validação ou teste não contribuem
# para o ajuste do modelo

cv = StratifiedKFold( # Validação cruzada com cinco iterações e estratificação por classe
    n_splits=5,
    shuffle=True,
    random_state=SEED # Para garantir reprodutibilidade com a seed
)

# Guardar os mesmos cinco folds para comparar os modelos nas mesmas divisões
cv_splits = list(
    cv.split(dados_train, dados_train["needs_review"])
)

# Verificação da dimensão e prevalência dos conjuntos
# O objetivo da estratificação é manter uma proporção semelhante de observações em cada classe
# nos conjuntos de treino e teste. Verifica-se a prevalência da classe positiva (needs_review = 1)
# em ambos os conjuntos
print("Training observations:", len(dados_train)) # 800
print("Testing observations:", len(dados_test)) # 200

print("Training prevalence:", dados_train["needs_review"].mean()) # 0.32375
print("Testing prevalence:", dados_test["needs_review"].mean()) # 0.325

# Variável de resposta para o modelo de regressão linear
y_train = dados_train["latency_s"] # Latência usada para ajustar o modelo de regressão linear
y_test = dados_test["latency_s"] # Latência usada para avaliar o modelo no conjunto de teste

# Preditores definidos para o modelo de regressão linear
features_modelo = [
    "prompt_tokens",
    "response_tokens",
    "concurrent_requests",
    "tokens_interaction", # Criada para captar a interação entre prompt_tokens e response_tokens
    "high_uncertainty" # Indicador de incerteza elevada (maior que 0,7)
]

# Avaliar a adequação do modelo apenas no conjunto de treino
# O scikit-learn usa a convenção de que valores de score mais altos são melhores
# Como um RMSE menor é melhor, o scikit-learn devolve −RMSE para manter a convenção de
# que valores de score mais altos são melhores. O sinal − exterior restaura o RMSE positivo
scores_cv = -cross_val_score(
    LinearRegression(), # Criar o modelo de regressão linear
    dados_train[features_modelo], # Preditores do conjunto de treino usados para ajustar o modelo
    y_train, # Variável a prever no conjunto de treino
    cv=cv_splits, # Divisões da validação cruzada
    scoring="neg_root_mean_squared_error" # RMSE devolvido com sinal negativo pelo scikit-learn
)

# Cada fold produz um RMSE nas suas 160 observações de validação
# A média resume o erro típico; o desvio-padrão mede a variação do erro entre os cinco folds
# Nos cinco folds, as previsões diferiram das latências observadas em cerca de 0,35s, em média quadrática
print(f"RMSE médio da validação cruzada: {scores_cv.mean():.7f}s")

# Os cinco valores de RMSE são muito semelhantes
# A variação do desempenho médio do modelo entre as cinco divisões treino–validação é de aproximadamente 0,01s
print(f"Desvio-padrão do RMSE entre folds: {scores_cv.std(ddof=1):.7f}s")

# Ajuste final utilizando a totalidade dos dados de treino
modelo_regressao = LinearRegression().fit(
    dados_train[features_modelo], y_train
)

# Previsão no conjunto de teste
# modelo_regressao foi ajustado anteriormente com os dados de treino
# dados_test[features_modelo] contém os preditores das 200 observações de teste
# A capacidade de generalização é avaliada comparando as previsões com as latências observadas
# O modelo de referência prevê a média da latência no treino para todas as observações de teste
y_pred = modelo_regressao.predict(dados_test[features_modelo])

# A referência prevê, para todas as observações de teste, a média da
# latência observada exclusivamente no conjunto de treino
y_pred_referencia = np.full(
    shape=y_test.shape,
    fill_value=y_train.mean()
)

resultados_teste = pd.DataFrame([
    {
        "Modelo": "Referência: média do treino",
        "RMSE no teste (s)": np.sqrt(
            mean_squared_error(y_test, y_pred_referencia)
        ),
        "R² no teste": r2_score(y_test, y_pred_referencia)
    },
    {
        "Modelo": "Regressão linear",
        "RMSE no teste (s)": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R² no teste": r2_score(y_test, y_pred)
    }
])

print("\nResultados no conjunto de teste:")
print(resultados_teste.round(8).to_string(index=False)) # neste caso o arredondamento é feito para 8 casas decimais, pois os valores de R² são muito pequenos

# Verificação matemática: a fórmula matricial reproduz predict()
X_matriz_train = dados_train[features_modelo].to_numpy() # converte os preditores das 800 observações de treino numa matriz X
# Obtem o vetor de coeficientes w e a interceção b estimados pelo modelo
w = modelo_regressao.coef_
b = modelo_regressao.intercept_
# calcula manualmente as previsões: ŷ = Xw + b
previsoes_matriz = X_matriz_train @ w + b
# cria um vetor com as 800 previsões calculadas pelo scikit-learn
# e compara as previsões manuais com as devolvidas pelo scikit-learn
previsoes_sklearn = modelo_regressao.predict(dados_train[features_modelo])
print("Previsões matriciais equivalentes a predict():",
      np.allclose(previsoes_matriz, previsoes_sklearn))

# Diagnóstico do modelo linear pela analise dos residuos
print("\nDiagnóstico do modelo linear pela análise dos resíduos:")
# Diagnóstico do modelo ajustado, no mesmo conjunto de treino
# Estamos nos dados de teino, fazemos poisso um diagnóstico dos pressupostos e qualidade do ajuste
X_diag = dados_train[features_modelo].to_numpy() # converte os preditores das 800 observações de treino numa matriz X_diag
y_diag = y_train.to_numpy() # converte a variável de resposta das 800 observações de treino num vetor y_diag
# calcula a previsão da latência para cada observação de treino
previstos_diag = modelo_regressao.predict(dados_train[features_modelo])
# calcula os resíduos como a diferença entre a latência observada e a prevista nos dados de treino
residuos_diag = y_diag - previstos_diag

# Vefica se ha alguma tendendica pa sobstimaou subestima da latencia, ou seja, se os residuos tem media diferente de zero
# Como divide em 4 gpos consegue veisso nos difencetes nges de valos de latencia prevista
# Comparar a média e a dispersão dos resíduos em quatro grupos
grupos = np.array_split(np.argsort(previstos_diag), 4)
resumo_residuos = pd.DataFrame([
    {"Grupo": i + 1, "Resíduo médio (s)": residuos_diag[g].mean(),
     "Desvio-padrão (s)": residuos_diag[g].std(ddof=1)}
    for i, g in enumerate(grupos)
])
print("Resíduos por grupo de latência prevista:")
print(resumo_residuos.round(4).to_string(index=False))

# Identificar possíveis valores extremos nos resíduos pelo método 1,5 × IQR
q1_residuos, q3_residuos = np.percentile(residuos_diag, [25, 75]) # quatil 1 0-25%, e 3 75%-100% 
aiq_residuos = q3_residuos - q1_residuos
limite_inferior = q1_residuos - 1.5 * aiq_residuos
limite_superior = q3_residuos + 1.5 * aiq_residuos
extremos = (residuos_diag < limite_inferior) | (residuos_diag > limite_superior)

# tem de identificar os indices dos valores extremos, e mostrar a latencia observada, prevista e o resíduo
tabela_extremos = pd.DataFrame({
    "Índice": dados_train.index[extremos],
    "Latência observada (s)": y_diag[extremos],
    "Latência prevista (s)": previstos_diag[extremos],
    "Resíduo (s)": residuos_diag[extremos],
})
print(f"\nLimites para os resíduos: {limite_inferior:.4f}s a {limite_superior:.4f}s")
print(f"Número de possíveis valores extremos: {extremos.sum()}")
print(tabela_extremos.round(4).to_string(index=False))

# Avaliar o efeito conjunto da remoção, sem alterar o modelo original
if extremos.any():
    modelo_sem_extremos = LinearRegression().fit(X_diag[~extremos], y_diag[~extremos]) # Novo modelo sem os valores extremos
    comparacao_coeficientes = pd.DataFrame({
        "Termo": ["Interceção"] + features_modelo,
        "Modelo original": np.r_[modelo_regressao.intercept_, modelo_regressao.coef_],
        "Sem valores extremos": np.r_[modelo_sem_extremos.intercept_, modelo_sem_extremos.coef_],
    })
    comparacao_coeficientes["Diferença"] = (
        comparacao_coeficientes["Sem valores extremos"]
        - comparacao_coeficientes["Modelo original"]
    )
    # Comparar ambos os modelos nas mesmas 800 observações de treino
    alteracoes = np.abs(
        modelo_sem_extremos.predict(X_diag) - previstos_diag
    )
    print("\nCoeficientes com e sem os possíveis valores extremos:")
    print(comparacao_coeficientes.to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    print(f"Alteração média absoluta das previsões no treino: {alteracoes.mean():.4f}s")
    print(f"Maior alteração absoluta das previsões no treino: {alteracoes.max():.4f}s")
else:
    print("Não há observações identificadas para a análise de sensibilidade.")

# Inspecionar padrões na média e na dispersão dos resíduos
fig, ax = plt.subplots(figsize=(5, 2.5))
ax.scatter(previstos_diag, residuos_diag, alpha=0.5, s=12)
ax.axhline(0, color="red", linestyle="--")
ax.set_xlabel("Latência prevista (s)")
ax.set_ylabel("Resíduo (s)")
ax.set_title("Resíduos vs. valores previstos")
plt.tight_layout()
plt.show()

# Diagnóstico da generalização no conjunto de teste
# Os erros de teste mostram se o modelo mantém um comportamento adequado
# em observações que não foram usadas no ajuste
# Se podemos generalizar o modelo para novos dados, 
# os erros de teste devem ter média próxima de zero e dispersão semelhante à dos resíduos do treino
y_teste_diag = y_test.to_numpy()
previstos_teste_diag = y_pred
residuos_teste_diag = y_teste_diag - previstos_teste_diag

# Fiz tambem os mesmos calculos de media e desvio padrao dos erros de teste, 
# dividindo em 4 grupos de latencia prevista
# Comparar a média e a dispersão dos erros em quatro grupos de previsão
# Nao adicionei esta parte no relatorio, mas é interessante para ver se ha algum padrao sistematico nos erros de teste
grupos_teste = np.array_split(np.argsort(previstos_teste_diag), 4)

resumo_residuos_teste = pd.DataFrame([
    {
        "Grupo": i + 1,
        "Resíduo médio (s)": residuos_teste_diag[g].mean(),
        "Desvio-padrão (s)": residuos_teste_diag[g].std(ddof=1),
    }
    for i, g in enumerate(grupos_teste)
])

print("\nErros de previsão por grupo no conjunto de teste:")
print(resumo_residuos_teste.round(4).to_string(index=False))

# Verificar visualmente se os erros têm um padrão sistemático
fig, ax = plt.subplots(figsize=(5, 2.5))
ax.scatter(previstos_teste_diag, residuos_teste_diag, alpha=0.5, s=12)
ax.axhline(0, color="red", linestyle="--")
ax.set_xlabel("Latência prevista (s)")
ax.set_ylabel("Erro de previsão (s)")
ax.set_title("Erros de previsão no conjunto de teste")
plt.show()

# %% 3. REGRESSÃO LOGÍSTICA PARA PREVISÃO DA NECESSIDADE DE REVISÃO
print("\nInicio do ajuste de modelos de regressão logística para previsão da necessidade de revisão.")
# Ajuste de modelos de regressão logística com e sem interação
# Variável que queremos prever: 1 = necessita de revisão; 0 = não necessita
# antes tinhamos y_train na regressão linear, agora temos y_train_logistica na regressão logística
# um unico vetor de resposta para os dois modelos logísticos, pois ambos usam a mesma variável resposta
y_train_logistica = dados_train["needs_review"]

# Codificar task_type usando qa como categoria de referência
# qa = 0, 0, 0
# as instruções drop=["qa"] garantem que a categoria de referência seja qa
# variáveis categóricas são codificadas para termos variaveis numericas 
# como variáveis dummy (0 ou 1) e a categoria de referência é omitida para evitar multicolinearidade
# As categorias possíveis são conhecidas no processo gerador, por isso são
# definidas explicitamente e mantêm-se iguais no treino, validação e teste
codificador_task = OneHotEncoder(
    categories=[["qa", "summarization", "code", "creative"]],
    drop=["qa"], # a referencia
    sparse_output=False,
    handle_unknown="error" # se aparecer outra categoria
)
# so aqui é que se faz a codificação
task_train_codificada = codificador_task.fit_transform(dados_train[["task_type"]])

# Converter as colunas codificadas num DataFrame
# task_train é um DataFrame com as colunas codificadas para cada tipo de tarefa, exceto a categoria de referência qa
task_train = pd.DataFrame(task_train_codificada,columns=codificador_task.get_feature_names_out(["task_type"]),index=dados_train.index)

# Construir a matriz de preditores do modelo aditivo, sem interação entre preditores,
# com uncertainty, source_coverage e task_type codificada
X_train_aditivo = pd.concat(
    [
        dados_train[["uncertainty", "source_coverage"]],
        task_train
    ],
    axis=1
)

# Modelo com interceção = modelo aditivo + interação uncertainty_x_source_coverage,
# com interceção, uncertainty, source_coverage e task_type codificada
X_train_interacao = X_train_aditivo.copy()

X_train_interacao["uncertainty_x_source_coverage"] = (
    dados_train["uncertainty"] * dados_train["source_coverage"]
)

# Aplicar ao conjunto de teste a mesma codificação aprendida no treino
task_test_codificada = codificador_task.transform(dados_test[["task_type"]])
task_test = pd.DataFrame(
    task_test_codificada,
    columns=codificador_task.get_feature_names_out(["task_type"]),
    index=dados_test.index
)

# Construir as matrizes de preditores do teste com as mesmas colunas dos modelos de treino
X_test_aditivo = pd.concat(
    [
        dados_test[["uncertainty", "source_coverage"]],
        task_test
    ],
    axis=1
)
X_test_interacao = X_test_aditivo.copy()
X_test_interacao["uncertainty_x_source_coverage"] = (
    dados_test["uncertainty"] * dados_test["source_coverage"]
)

print("Modelo aditivo e com interação preparados para ajuste. Dados separados em teste e treino corretamente. \nInício do ajuste dos modelos logísticos:")
# Ajustar os dois modelos sem regularização para estimar coeficientes não penalizados
# Esta escolha torna a comparação com o processo gerador mais direta. A regularização é uma
# técnica que pode controlar o sobreajuste ao penalizar coeficientes de grande magnitude
# max_iter define o número máximo de iterações do algoritmo
modelo_aditivo = LogisticRegression(
    penalty=None, # Sem regularização
    max_iter=10000,
    tol=1e-8
)

modelo_interacao = LogisticRegression(
    penalty=None,
    max_iter=10000,
    tol=1e-8
)
 
# Ajusta os modelos aos dados de treino
modelo_aditivo.fit(X_train_aditivo, y_train_logistica)
modelo_interacao.fit(X_train_interacao, y_train_logistica)

# Reunir interceção e coeficientes dos dois modelos numa tabela coef_aditivo
coef_aditivo = pd.Series(
    np.r_[modelo_aditivo.intercept_, modelo_aditivo.coef_[0]],
    index=["Interceção"] + X_train_aditivo.columns.tolist(),
    name="Modelo aditivo"
)

# Reunir interceção e coeficientes dos dois modelos numa tabela coef_interacao
coef_interacao = pd.Series(
    np.r_[modelo_interacao.intercept_, modelo_interacao.coef_[0]],
    index=["Interceção"] + X_train_interacao.columns.tolist(),
    name="Modelo com interação"
)

tabela_coef_logistica = pd.concat(
    [coef_aditivo, coef_interacao],
    axis=1
)

print("\nCoeficientes estimados na regressão logística:")
print(tabela_coef_logistica.round(4).to_string())

print("\nNúmero de iterações:")
print("Modelo aditivo:", modelo_aditivo.n_iter_[0]) # so fez 25 
print("Modelo com interação:", modelo_interacao.n_iter_[0]) # so fez 31

# Seleção do limiar e avaliação dos modelos logísticos

# O limiar é escolhido apenas com os dados de treino: entre os limiares com
# sensibilidade de pelo menos 90%, escolhe-se o de maior especificidade


# Variável resposta usada apenas para a avaliação final no conjunto de teste
y_test_logistica = dados_test["needs_review"]

# Os dois modelos usam as matrizes já preparadas acima. O modelo com interação
# inclui a coluna uncertainty_x_source_coverage; o modelo aditivo não a inclui
modelos_logisticos = {
    "Aditivo": {
        "modelo": modelo_aditivo,
        "X_train": X_train_aditivo,
        "X_test": X_test_aditivo,
    },
    "Com interação": {
        "modelo": modelo_interacao,
        "X_train": X_train_interacao,
        "X_test": X_test_interacao,
    },
}

# Critério definido para a seleção dos limiares: pelo menos 90% dos casos que
# necessitam de revisão sao identificados corretamente
sensibilidade_minima = 0.90
# Guardar o limiar, as probabilidades de validação e os resultados de cada modelo
limiares_logisticos = {} # cada modelo tem o seu limiar selecionado com base na validação cruzada
probabilidades_validacao = {} # pobabilidade calculada
curvas_roc = {}
resultados_validacao = []

# para o modelo aditivo e com interacao
for nome, configuracao in modelos_logisticos.items(): # extrai as variaveis junto com o modelo
    print(f"modelo:{nome}")
    modelo = configuracao["modelo"]
    print(f"modelo:{modelo}")
    X_train_modelo = configuracao["X_train"]
    # Cada probabilidade é calculada por um modelo que não usou essa observação
    # ccross validations
    probabilidades = cross_val_predict(
        modelo,
        X_train_modelo,
        y_train_logistica,
        cv=cv_splits,
        method="predict_proba"
    )[:, 1]
    probabilidades_validacao[nome] = probabilidades

    # A curva ROC calcula a sensibilidade e a taxa de falsos positivos para todos
    # os limiares possíveis. A especificidade é igual a 1 menos essa taxa
    fpr, sensibilidade, limiares = roc_curve(
        y_train_logistica,
        probabilidades,
        drop_intermediate=False # para construir a curva os pontos sao guardados
    )
    especificidade = 1 - fpr

    # Identificar os limiares que cumprem a sensibilidade mínima (90%) e excluir o valor
    # infinito que a função roc_curve inclui como ponto inicial da curva
    elegiveis = np.flatnonzero(
        (sensibilidade >= sensibilidade_minima)
        & np.isfinite(limiares)
    )

    # Entre os limiares elegíveis, escolher o que produz a maior especificidade
    melhor_indice = elegiveis[np.argmax(especificidade[elegiveis])]
    limiar = limiares[melhor_indice]
    limiares_logisticos[nome] = limiar
    # Guardar os pontos da curva e o ponto escolhido para os representar no gráfico
    curvas_roc[nome] = {
        "fpr": fpr,
        "sensibilidade": sensibilidade,
        "melhor_indice": melhor_indice,
    }

    resultados_validacao.append({
        "Modelo": nome,
        "Limiar": limiar,
        "Sensibilidade (%)": sensibilidade[melhor_indice] * 100,
        "Especificidade (%)": especificidade[melhor_indice] * 100
    })

# Reunir, para cada modelo, o limiar selecionado e o desempenho obtido na validação cruzada
tabela_validacao = pd.DataFrame(resultados_validacao).set_index("Modelo")

# Representar as curvas ROC calculadas com as probabilidades de validação cruzada
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Referência aleatória")
ax.axhline(
    sensibilidade_minima,
    color="black",
    linestyle=":",
    label="Sensibilidade mínima (90%)"
)

for nome, curva in curvas_roc.items():
    ax.plot(curva["fpr"], curva["sensibilidade"], label=f"Modelo {nome}")
    indice = curva["melhor_indice"]
    ax.scatter(
        curva["fpr"][indice],
        curva["sensibilidade"][indice],
        s=45,
        zorder=3
    )

ax.set(
    xlim=(0, 1),
    ylim=(0, 1.02),
    xlabel="Taxa de falsos positivos",
    ylabel="Sensibilidade",
    title="Curvas ROC na validação cruzada"
)
ax.legend()
plt.tight_layout()
plt.show()

# Os modelos já foram ajustados aos 800 pedidos de treino e são avaliados uma
# única vez nos 200 pedidos de teste, usando o limiar escolhido para cada modelo

matrizes_confusao = {}
resultados_classificacao = []

# Avaliar as classificações finais no conjunto de teste
for nome, configuracao in modelos_logisticos.items():
    modelo = configuracao["modelo"]
    X_test_modelo = configuracao["X_test"]
    # Os modelos já foram ajustados aos 800 pedidos de treino para estimar os coeficientes

    # Estimar a prever probabilidade de necessidade de revisão nos 200 pedidos de teste com base nos preditores
    probabilidades_teste = modelo.predict_proba(X_test_modelo)[:, 1]
    # Converter probabilidades em classes: 1 quando a probabilidade é pelo menos o limiar selecionado
    
    previsoes_teste = (
        probabilidades_teste >= limiares_logisticos[nome]
    ).astype(int)

    # fazer a confusion matrix para comparar previoes com real
    matriz = confusion_matrix(
        y_test_logistica,
        previsoes_teste,
        labels=[0, 1]
    )
    # A matriz mantém a ordem: [[verdadeiros negativos, falsos positivos],
    # [falsos negativos, verdadeiros positivos]]
    vn, fp, fn, vp = matriz.ravel()
    matrizes_confusao[nome] = matriz

    # Calcular métricas de classificação a partir das classes previstas no teste
    resultados_classificacao.append({
        "Modelo": nome,
        "Exatidão (%)": accuracy_score(
            y_test_logistica,
            previsoes_teste
        ) * 100,
        "Sensibilidade (%)": recall_score(
            y_test_logistica,
            previsoes_teste
        ) * 100,
        "Especificidade (%)": vn / (vn + fp) * 100,
        "Precisão (%)": precision_score(
            y_test_logistica,
            previsoes_teste,
            zero_division=0
        ) * 100
    })

# Organizar as métricas de classificação numa tabela por modelo para facilitar a comparação
tabela_classificacao = pd.DataFrame(
    resultados_classificacao
).set_index("Modelo")

print("\nSeleção do limiar na validação cruzada:")
print(tabela_validacao.round(4).to_string())

print("\nMatrizes de confusão no conjunto de teste:")
for nome, matriz in matrizes_confusao.items():
    print(f"{nome}:\n{matriz}")

print("\nMétricas de classificação no conjunto de teste:")
print(tabela_classificacao.round(2).to_string())

# Avaliar a qualidade das probabilidades no treino e na validação cruzada
resultados_perda = []

for nome, configuracao in modelos_logisticos.items():
    modelo = configuracao["modelo"]
    X_train_modelo = configuracao["X_train"]

    # Comparar a perda logística no treino com a perda calculada pelas probabilidades
    # fora do fold, que estima o desempenho de validação sem reutilizar o ajuste
    resultados_perda.append({
        "Modelo": nome,
        "Log loss treino": log_loss(
            y_train_logistica,
            modelo.predict_proba(X_train_modelo)[:, 1]
        ),
        "Log loss validação cruzada": log_loss(
            y_train_logistica,
            probabilidades_validacao[nome]
        )
    })

# Organizar as perdas numa tabela por modelo para facilitar a comparação
tabela_perdas = pd.DataFrame(resultados_perda).set_index("Modelo")

print("\nLog loss no treino e na validação cruzada:")
print(tabela_perdas.round(4).to_string())


# %% 4. XGBOOST

# O XGBoost usa as mesmas variáveis já codificadas no modelo logístico aditivo
# task_type é representada pelas colunas summarization, code e creative, sendo
# qa a categoria de referência, representada por três zeros
# Há conjuntos de treino e teste; não existe um conjunto fixo de validação,
# pois a validação é feita por cross-validation dentro do conjunto de treino

def criar_modelo_xgboost(parametros):
    """Criar um classificador XGBoost
    Como isto se vai repetir nos folds, é melhor so ser escrito uma vez"""
    return XGBClassifier(
        objective="binary:logistic", # estamos a prever uma variavel binaria. esta opcaod evolve probabilidades
        eval_metric="logloss", 
        importance_type="gain",
        random_state=SEED, # manter reproducibildade
        n_jobs=1,
        **parametros,
    )

# Reutilizar a matriz já preparada para o modelo logístico aditivo
X_train_xgb = X_train_aditivo.copy()
X_test_xgb = X_test_aditivo.copy()
y_train_xgb = dados_train["needs_review"]
y_test_xgb = dados_test["needs_review"]

# São avaliadas 32 combinações, 2^5. A configuração com a menor média de log loss nos cinco folds
# é selecionada. O desvio-padrão mostra a variação da perda entre os folds
# parâmetros do XGBoost a avaliar
grelha_xgb = {
    "max_depth": [2, 3],
    "learning_rate": [0.05, 0.10],
    "n_estimators": [100, 200],
    "reg_lambda": [1, 5],
    "min_child_weight": [1, 5],
}

resultados_afinacao_xgb = []
# Iterar sobre todas as combinações de hiperparâmetros
for parametros in ParameterGrid(grelha_xgb):
    perdas_folds = []

    for indices_ajuste, indices_validacao in cv_splits:
        # Criar um modelo XGBoost novo para esta combinação de hiperparâmetros e este fold
        modelo_xgb = criar_modelo_xgboost(parametros)
        modelo_xgb.fit(
            X_train_xgb.iloc[indices_ajuste],
            y_train_xgb.iloc[indices_ajuste],
        )

        probabilidades_fold_xgb = modelo_xgb.predict_proba(
            X_train_xgb.iloc[indices_validacao]
        )[:, 1]

        perdas_folds.append(log_loss(
            y_train_xgb.iloc[indices_validacao],
            probabilidades_fold_xgb,
        ))

    resultados_afinacao_xgb.append({
        "Parâmetros": parametros,
        "Log loss média": np.mean(perdas_folds),
        "Desvio-padrão": np.std(perdas_folds, ddof=1),
    })

melhor_resultado_xgb = min(
    resultados_afinacao_xgb,
    key=lambda resultado: resultado["Log loss média"],
)
melhores_parametros_xgb = melhor_resultado_xgb["Parâmetros"]

print("\nConfiguração selecionada do XGBoost:")
print(melhores_parametros_xgb)
print(
    "Log loss média na validação cruzada: "
    f"{melhor_resultado_xgb['Log loss média']:.4f}"
)
print(
    "Desvio-padrão da log loss entre folds: "
    f"{melhor_resultado_xgb['Desvio-padrão']:.4f}"
)

# a tabela com todas as combinacoes, log loss e desvio padrao para e
tabela_afinacao_xgb = pd.DataFrame([
    {
        **resultado["Parâmetros"],
        "Log loss média": resultado["Log loss média"],
        "Desvio-padrão": resultado["Desvio-padrão"],
    }
    for resultado in resultados_afinacao_xgb
]).sort_values("Log loss média")

print("\nResultados da afinação do XGBoost:")
print(tabela_afinacao_xgb.round(4).to_string(index=False))

# O limiar é escolhido com probabilidades obtidas fora do fold: cada observação
# de treino é prevista por um modelo que não foi ajustado com essa observação
# Entre os limiares com sensibilidade de pelo menos 90%, escolhe-se o de maior
# especificidade

probabilidades_validacao_xgb = np.empty(len(X_train_xgb))

# em cada fold
for indices_ajuste, indices_validacao in cv_splits:
    # Criar um modelo novo XGBoost com o criar_modelo_xgboost para este fold com 
    # os hiperparâmetros selecionados melhores_parametros_xgb
    modelo_xgb = criar_modelo_xgboost(melhores_parametros_xgb)
    modelo_xgb.fit(
        X_train_xgb.iloc[indices_ajuste],
        y_train_xgb.iloc[indices_ajuste],
    )
    probabilidades_validacao_xgb[indices_validacao] = modelo_xgb.predict_proba(
        X_train_xgb.iloc[indices_validacao]
    )[:, 1]

fpr_xgb, sensibilidade_xgb, limiares_xgb = roc_curve(
    y_train_xgb,
    probabilidades_validacao_xgb,
    drop_intermediate=False,
)
especificidade_xgb = 1 - fpr_xgb

indices_elegiveis_xgb = np.flatnonzero(
    (sensibilidade_xgb >= sensibilidade_minima)
    & np.isfinite(limiares_xgb)
)

if len(indices_elegiveis_xgb) == 0:
    raise ValueError("Não foi encontrado um limiar elegível para o XGBoost.")

melhor_indice_xgb = indices_elegiveis_xgb[
    np.argmax(especificidade_xgb[indices_elegiveis_xgb])
]
limiar_xgb = limiares_xgb[melhor_indice_xgb]

print(f"\nLimiar selecionado: {limiar_xgb:.4f}")

# O modelo final é ajustado com as 800 observações de treino. O conjunto de teste
# permanece guardado e é usado uma única vez para a avaliação final

# Criar o modelo XGBoost final com os hiperparâmetros selecionados antes de o ajustar ao treino completo
modelo_xgb_final = criar_modelo_xgboost(melhores_parametros_xgb)
modelo_xgb_final.fit(X_train_xgb, y_train_xgb)

probabilidades_teste_xgb = modelo_xgb_final.predict_proba(X_test_xgb)[:, 1]
previsoes_teste_xgb = (probabilidades_teste_xgb >= limiar_xgb).astype(int)

matriz_confusao_xgb = confusion_matrix(
    y_test_xgb,
    previsoes_teste_xgb,
    labels=[0, 1],
)
vn_xgb, fp_xgb, fn_xgb, vp_xgb = matriz_confusao_xgb.ravel()

print("\nMatriz de confusão do XGBoost no conjunto de teste:")
print(matriz_confusao_xgb)

metricas_xgb = pd.Series({
    "Exatidão (%)": accuracy_score(y_test_xgb, previsoes_teste_xgb) * 100,
    "Sensibilidade (%)": recall_score(y_test_xgb, previsoes_teste_xgb) * 100,
    "Especificidade (%)": vn_xgb / (vn_xgb + fp_xgb) * 100,
    "Precisão (%)": precision_score(
        y_test_xgb,
        previsoes_teste_xgb,
        zero_division=0,
    ) * 100,
    "Log loss no teste": log_loss(y_test_xgb, probabilidades_teste_xgb),
})

print("\nMétricas do XGBoost no conjunto de teste:")
print(metricas_xgb.round(4).to_string())

# as caracteristicas e a sua importancia vem do gain
nomes_caracteristicas_xgb = X_train_xgb.columns
importancias_xgb = modelo_xgb_final.feature_importances_ # o feature_importances_ usa o gain por defeito

tabela_importancias_xgb = pd.DataFrame({
    "Característica": nomes_caracteristicas_xgb,
    "Importância": importancias_xgb,
}).sort_values("Importância", ascending=False)

print("\nImportância das características no XGBoost:")
print(tabela_importancias_xgb.round(4).to_string(index=False))
