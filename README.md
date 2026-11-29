# Obesify — Classificação do Estado Nutricional

**Integrantes:** Ana Clara Silvestre, Caio Victor Santos e Matheus Camarotto.

## Problema
Estimar a classificação do estado nutricional, identificar fatores do perfil que merecem atenção e apresentar orientações educativas adequadas às respostas.

## Dataset
[Estimation of Obesity Levels Based on Eating Habits and Physical Condition — UCI](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition)

## Métricas
- F1-score
- Precisão (Precision)
- Recall
- Matriz de confusão

## Baseline
`DummyClassifier` (Scikit-learn).

## Como executar
1. Crie um ambiente virtual com Python 3.12.
2. Instale as dependências: `pip install -r requirements.txt` (as versões são fixas, porque o `pipeline.joblib` depende do scikit-learn 1.9.1).
3. Abra os notebooks no Jupyter e execute todas as células, de cima para baixo:
   - `notebooks/01_eda.ipynb`: EDA e pré-processamento (Entrega 2). Baixa o dataset da UCI com `ucimlrepo` (ID 544).
   - `notebooks/02_modelo.ipynb`: comparação, ajuste, teste, análise de erros e geração dos artefatos (Entrega 3). Lê a cópia local `data/ObesityDataSet_raw_and_data_sinthetic.csv`, o mesmo arquivo da UCI, para rodar sem internet.

## Estrutura
```
data/       dataset da UCI
notebooks/  01_eda.ipynb (E2), 02_modelo.ipynb (E3)
src/        limpeza.py: limpar(df), usada no treino e pela API
models/     pipeline.joblib (pré-processador + modelo) e modelo.json (versão, métricas, entradas)
```

## Decisões de pré-processamento
| Coluna(s) | Tipo | Decisão | Onde |
|---|---|---|---|
| Age | Numérica | Valores <= 0 ou > 120 viram ausentes; imputação pela mediana e escala | `limpar(df)` + Pipeline |
| Height, Weight | Numéricas | Valores <= 0 viram ausentes; imputação pela mediana e escala; manter valores plausíveis | `limpar(df)` + Pipeline |
| FCVC, NCP, CH2O, FAF, TUE | Numéricas/ordinais | Manter como numéricas nesta versão; mediana e escala | Pipeline |
| Gender, family_history_with_overweight, FAVC, SMOKE, SCC | Categóricas/binárias | Moda + One-Hot Encoding | Pipeline |
| CAEC, CALC, MTRANS | Categóricas nominais | Moda + One-Hot Encoding | Pipeline |
| NObeyesdad | Alvo | Separar como `y`; nunca usar como entrada | Fora do pré-processamento |

Duplicatas exatas são contabilizadas e removidas antes da divisão. A função `limpar(df)` faz somente operações linha a linha. Imputação, escala e codificação são aprendidas dentro do Pipeline, usando somente dados de treino. `OneHotEncoder(handle_unknown='ignore')` permite categorias não vistas durante o treino.

## EDA
O notebook responde às cinco perguntas exigidas:
1. Distribuição do alvo.
2. Dados ausentes.
3. Distribuição das variáveis.
4. Relação das variáveis com o alvo.
5. Redundância entre variáveis numéricas.

Cada análise inclui observação e decisão impressas ou documentadas no notebook. A tabela de frequências, estatísticas e correlações é gerada durante a execução; os valores efetivos devem ser registrados após executar o notebook.

## Validação
O notebook:
- separa treino/teste com `test_size=0.20`, `stratify=y` e `random_state=42`;
- mantém o teste reservado para a Entrega 3;
- verifica que o pré-processamento preserva o número de linhas e não produz NaN;
- compara `DummyClassifier(strategy='most_frequent')` e Regressão Logística por validação cruzada de 5 dobras, usando F1-macro.

## Modelo (Entrega 3)

Notebook: `notebooks/02_modelo.ipynb`. Mesma limpeza (`src/limpeza.py`), mesma divisão da E2 (1.669 linhas de treino e 418 de teste, depois de remover 24 duplicatas) e mesmo pré-processador para todos os candidatos.

### Comparação: mesma régua
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, métrica **F1-macro** (definida na E1), pré-processador dentro do Pipeline.

| Modelo | Treino | Validação | Desvio | Leitura |
|---|---|---|---|---|
| SVM (RBF) | 0,957 | **0,903** | ± 0,027 | melhor média; gap de 0,054 |
| **Árvore de decisão** (`max_depth=6`) | 0,924 | 0,885 | ± 0,010 | empata com o SVM; mais explicável e estável |
| Regressão logística | 0,892 | 0,863 | ± 0,025 | fronteira linear não reproduz peso/altura² |
| k-NN | 0,876 | 0,798 | ± 0,017 | overfitting (gap de 0,078) |
| MLP | 0,759 | 0,723 | ± 0,074 | underfitting e instável |
| Baseline (Dummy) | 0,041 | 0,041 | ± 0,000 | régua mínima |

### Escolha
A regra foi definida antes de olhar a tabela: o melhor candidato e todos a menos de um desvio dele estão empatados, e no desempate fica o mais simples (logística < árvore < k-NN < SVM < MLP). O SVM (0,903 ± 0,027) e a árvore (0,885) empatam, então **a árvore de decisão foi escolhida**: é explicável (serve ao objetivo de mostrar fatores do perfil), tem o menor desvio e menos overfitting que o SVM.

### Ajuste
`GridSearchCV` apenas no treino, 15 combinações de `max_depth` × `min_samples_leaf`. Melhor resultado: `max_depth=12, min_samples_leaf=1`, com F1-macro na CV de **0,885 → 0,916 ± 0,010**. O treino chega a 0,997 (gap de 0,08). `max_depth=8` ficou a menos de um desvio e seria mais conservador; a escolha foi registrada antes do teste e não foi alterada depois.

### Teste (aberto uma única vez)
| | F1-macro | Acurácia |
|---|---|---|
| Validação cruzada | 0,916 ± 0,010 | — |
| **Teste** | **0,926** | 0,928 |

CV e teste estão próximos: o modelo generaliza. Recall por classe no teste: Insufficient 0,906 · Normal 0,877 · **Overweight I 0,836** (a mais difícil) · Overweight II 0,966 · Obesity I 0,929 · Obesity II 0,983 · Obesity III 0,985.

### Análise de erros
- 30 erros em 418, e **27 são entre classes vizinhas**. Nenhuma pessoa com obesidade foi classificada como peso normal ou insuficiente.
- Os erros **não** estão mais perto dos limites de IMC do que os acertos. O modelo recebe peso e altura separados e aproxima a razão peso/altura² em degraus, e essa aproximação é pior na região de menor peso.
- Acerto menor para: pessoas com até 18 anos (80%), pessoas sem histórico familiar de sobrepeso (84%) e o quartil de menor peso (89%).

### Desconfie do bom demais
- Na importância por permutação, `Weight` (queda de 0,72 no F1) e `Height` (0,29) dominam; os hábitos quase não pesam.
- Uma árvore com 3 níveis **usando só o IMC** chega a **0,953** na CV, acima do modelo final. O rótulo `NObeyesdad` é uma regra de IMC (cortes em ≈ 18,5 / 24,9 / 27,0 / 29,9 / 34,4 / 39,3).
- Sem peso e altura, o mesmo modelo cai para 0,722: os hábitos têm sinal, mas bem menor.
- **Conclusão:** o alvo é calculado. O modelo reproduz a regra de IMC do dataset, não o fenômeno real. As orientações sobre hábitos mostradas ao usuário são educativas, não uma causa estimada pelo modelo.

### Para quem não usar
Menores de 18 anos (o IMC adulto não se aplica e o treino começa aos 15), pessoas fora das faixas de idade, altura e peso registradas em `models/modelo.json`, atletas, gestantes e idosos (o IMC não distingue gordura de músculo ou gestação), e populações diferentes da amostra (México, Peru e Colômbia, ~77% de dados sintéticos). Não serve como diagnóstico.

### Artefatos para a API (E4)
- `models/pipeline.joblib`: pré-processador + árvore num único `Pipeline`.
- `models/modelo.json`: versão (`arvore-v1`), métrica, CV, teste, recall por classe, classes, faixas e valores de entrada, versão do scikit-learn.
- `src/limpeza.py`: `limpar(df)`, a ser aplicada à entrada crua antes de `predict`.

```python
import joblib, pandas as pd
from src.limpeza import limpar
PIPELINE = joblib.load("models/pipeline.joblib")
PIPELINE.predict(limpar(pd.DataFrame([entrada])))
```