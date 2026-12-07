# Obesify — Classificação do Estado Nutricional

> Dado o perfil (sexo, idade, altura, peso, histórico familiar) e os hábitos de uma pessoa adulta, prever a classificação do seu estado nutricional para que ela entenda em que faixa está, veja quais fatores do seu perfil merecem atenção e receba orientações educativas.

**Integrantes:** Ana Clara Silvestre, Caio Victor Santos e Matheus Camarotto.
**Disciplina:** Machine Learning · TADS · IFMS Campus Três Lagoas

**Vídeo de demonstração:** [demonstracao.mov](demonstracao.mov)

## Como rodar

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload          # terminal 1 · API em http://localhost:8000/docs
streamlit run app/app.py               # terminal 2 · interface em http://localhost:8501
```

Testes da API: `python -m pytest tests -q`

As versões em `requirements.txt` são fixas: o `pipeline.joblib` foi salvo com o scikit-learn 1.9.1 e pode não abrir em outra versão. Se a API rodar em outro endereço, informe à interface com `API_URL=http://... streamlit run app/app.py`.

### Estrutura
```
data/       dataset da UCI
notebooks/  01_eda.ipynb (E2), 02_modelo.ipynb (E3)
src/        limpeza.py: limpar(df), usada no treino e pela API
            orientacoes.py: fatores do perfil e orientações educativas (E4)
models/     pipeline.joblib (pré-processador + modelo) e modelo.json (versão, métricas, entradas)
api/        main.py: API FastAPI (E4)
app/        app.py: interface Streamlit (E4)
tests/      test_api.py: testes automáticos da API (E4)
```

### Reproduzir os notebooks
Abra no Jupyter e execute todas as células, de cima para baixo:
- `notebooks/01_eda.ipynb`: EDA e pré-processamento (E2). Baixa o dataset da UCI com `ucimlrepo` (ID 544).
- `notebooks/02_modelo.ipynb`: comparação, ajuste, teste, análise de erros e geração dos artefatos (E3). Lê a cópia local em `data/`, para rodar sem internet.

## 1. Problema e usuário (E1)
Estimar a classificação do estado nutricional, identificar fatores do perfil que merecem atenção e apresentar orientações educativas adequadas às respostas.

- **Usuário:** uma pessoa adulta que preenche o formulário sobre si mesma. Com a resposta, ela decide se vale rever hábitos e procurar acompanhamento de saúde. Não é uma ferramenta de diagnóstico.
- **Tipo:** classificação multiclasse (7 classes) · **Alvo:** `NObeyesdad`
- **Métrica principal:** F1-macro, porque dá o mesmo peso às sete classes. Também acompanhamos precisão, recall por classe e matriz de confusão. **Baseline:** `DummyClassifier`.

## 2. Dados (E1)
- **Fonte:** [Estimation of Obesity Levels Based on Eating Habits and Physical Condition — UCI](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) · **Licença:** CC BY 4.0 · **Tamanho:** 2.111 linhas × 17 colunas (16 entradas + alvo)
- **Origem:** pessoas de 14 a 61 anos do México, Peru e Colômbia; cerca de 77% dos registros foram gerados sinteticamente (SMOTE) e 23% vieram de um questionário on-line.

**Dicionário das colunas de entrada**

| Coluna | Pergunta no formulário | Valores |
|---|---|---|
| `Gender` | Sexo | Female, Male |
| `Age` | Idade (anos) | número |
| `Height` | Altura (metros) | número |
| `Weight` | Peso (kg) | número |
| `family_history_with_overweight` | Alguém da família tem ou teve sobrepeso? | no, yes |
| `FAVC` | Come alimentos muito calóricos com frequência? | no, yes |
| `FCVC` | Come verduras e legumes nas refeições? | 1 nunca · 2 às vezes · 3 sempre |
| `NCP` | Refeições principais por dia | 1 a 4 (4 = mais de 3) |
| `CAEC` | Belisca entre as refeições? | no, Sometimes, Frequently, Always |
| `SMOKE` | Fuma? | no, yes |
| `CH2O` | Água por dia | 1 < 1 L · 2 1–2 L · 3 > 2 L |
| `SCC` | Acompanha as calorias que consome? | no, yes |
| `FAF` | Dias por semana de atividade física | 0 nenhum · 1 1–2 · 2 2–4 · 3 4–5 |
| `TUE` | Tempo por dia em telas | 0 0–2 h · 1 3–5 h · 2 > 5 h |
| `CALC` | Consome bebida alcoólica? | no, Sometimes, Frequently, Always |
| `MTRANS` | Meio de transporte mais usado | Automobile, Bike, Motorbike, Public_Transportation, Walking |

## 3. Decisões de pré-processamento (E2)
| Coluna(s) | Tipo | Decisão | Onde |
|---|---|---|---|
| Age | Numérica | Valores <= 0 ou > 120 viram ausentes; imputação pela mediana e escala | `limpar(df)` + Pipeline |
| Height, Weight | Numéricas | Valores <= 0 viram ausentes; imputação pela mediana e escala; manter valores plausíveis | `limpar(df)` + Pipeline |
| FCVC, NCP, CH2O, FAF, TUE | Numéricas/ordinais | Manter como numéricas nesta versão; mediana e escala | Pipeline |
| Gender, family_history_with_overweight, FAVC, SMOKE, SCC | Categóricas/binárias | Moda + One-Hot Encoding | Pipeline |
| CAEC, CALC, MTRANS | Categóricas nominais | Moda + One-Hot Encoding | Pipeline |
| NObeyesdad | Alvo | Separar como `y`; nunca usar como entrada | Fora do pré-processamento |

Duplicatas exatas são contabilizadas e removidas antes da divisão. A função `limpar(df)` faz somente operações linha a linha. Imputação, escala e codificação são aprendidas dentro do Pipeline, usando somente dados de treino. `OneHotEncoder(handle_unknown='ignore')` permite categorias não vistas durante o treino.

### EDA
O notebook responde às cinco perguntas exigidas:
1. Distribuição do alvo.
2. Dados ausentes.
3. Distribuição das variáveis.
4. Relação das variáveis com o alvo.
5. Redundância entre variáveis numéricas.

Cada análise inclui observação e decisão impressas ou documentadas no notebook. A tabela de frequências, estatísticas e correlações é gerada durante a execução; os valores efetivos devem ser registrados após executar o notebook.

### Validação
O notebook:
- separa treino/teste com `test_size=0.20`, `stratify=y` e `random_state=42`;
- mantém o teste reservado para a Entrega 3;
- verifica que o pré-processamento preserva o número de linhas e não produz NaN;
- compara `DummyClassifier(strategy='most_frequent')` e Regressão Logística por validação cruzada de 5 dobras, usando F1-macro.

## 4. Modelo (E3)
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

### Onde o modelo erra
- 30 erros em 418, e **27 são entre classes vizinhas**. Nenhuma pessoa com obesidade foi classificada como peso normal ou insuficiente.
- Os erros **não** estão mais perto dos limites de IMC do que os acertos. O modelo recebe peso e altura separados e aproxima a razão peso/altura² em degraus, e essa aproximação é pior na região de menor peso.
- Acerto menor para: pessoas com até 18 anos (80%), pessoas sem histórico familiar de sobrepeso (84%) e o quartil de menor peso (89%).

### Desconfie do bom demais
- Na importância por permutação, `Weight` (queda de 0,72 no F1) e `Height` (0,29) dominam; os hábitos quase não pesam.
- Uma árvore com 3 níveis **usando só o IMC** chega a **0,953** na CV, acima do modelo final. O rótulo `NObeyesdad` é uma regra de IMC (cortes em ≈ 18,5 / 24,9 / 27,0 / 29,9 / 34,4 / 39,3).
- Sem peso e altura, o mesmo modelo cai para 0,722: os hábitos têm sinal, mas bem menor.
- **Conclusão:** o alvo é calculado. O modelo reproduz a regra de IMC do dataset, não o fenômeno real. As orientações sobre hábitos mostradas ao usuário são educativas, não uma causa estimada pelo modelo.

## 5. Aplicação (E4)

### Arquitetura
```
Usuário ──► Interface (Streamlit, :8501) ──JSON──► API (FastAPI, :8000) ──► limpar(df) ──► pipeline.joblib
                ▲                                     │ valida (pydantic)
                └── classificação + fatores do perfil + orientações + versão + aviso ◄──┘
                                                      │ src/orientacoes.py
```
A interface **nunca abre o `.joblib`**: quem consulta o modelo é a API. O pipeline e o `modelo.json` são carregados uma vez, quando a API sobe. A URL da API pode ser trocada pela variável de ambiente `API_URL`.

### Endpoints
| Método | Rota | O que faz |
|---|---|---|
| POST | `/predict` | valida a entrada, aplica `limpar(df)`, consulta o pipeline e devolve a classificação estimada, os fatores do perfil e as orientações |
| GET | `/health` | a API está no ar? (`{"status": "ok", "modelo": "arvore-v1"}`) |
| GET | `/modelo` | informações públicas do modelo: algoritmo, métricas e entradas esperadas |

### `POST /predict`: exemplo de requisição e resposta
```json
{"Gender": "Female", "Age": 24, "Height": 1.65, "Weight": 58.0,
 "family_history_with_overweight": "yes", "FAVC": "yes", "FCVC": 2, "NCP": 3,
 "CAEC": "Sometimes", "SMOKE": "no", "CH2O": 2, "SCC": "no", "FAF": 1, "TUE": 1,
 "CALC": "Sometimes", "MTRANS": "Public_Transportation"}
```
```json
{
  "previsao": "Normal_Weight",
  "rotulo": "Peso normal",
  "confianca": 1.0,
  "probabilidades": {"Normal_Weight": 1.0, "...": 0.0},
  "imc": 21.3,
  "fatores_modelo": [{"campo": "Weight", "nome": "Peso", "respondido": true}, "..."],
  "fatores_atencao": [{"campo": "FAVC", "fator": "Alimentos muito calóricos",
                       "motivo": "Você come alimentos muito calóricos com frequência.",
                       "orientacao": "Prefira comida de verdade (...)"}, "..."],
  "pontos_positivos": ["Não fuma."],
  "orientacoes": ["Continue com os hábitos que estão funcionando (...)"],
  "modelo": "arvore-v1",
  "aviso": "Resultado educativo (...)"
}
```

A resposta tem três partes, que a interface mostra nesta ordem:
1. **Classificação estimada:** `rotulo`, `confianca` e `imc`.
2. **Fatores do perfil:**
   - `fatores_modelo`: as perguntas que a árvore consultou no caminho até a classificação desta pessoa; as não respondidas são marcadas, porque o modelo usou o valor mais comum do treino.
   - `fatores_atencao` e `pontos_positivos`: as respostas de hábitos que merecem atenção ou que já ajudam.
3. **Orientações educativas:** uma por fator de atenção (`orientacao`) e as gerais da classificação (`orientacoes`).

Os fatores de atenção e as orientações vêm de regras escritas pelo grupo em `src/orientacoes.py`, a partir do Guia Alimentar para a População Brasileira (Ministério da Saúde, 2014) e das diretrizes da OMS para atividade física (2020). **Não são causas estimadas pelo modelo:** a E3 mostrou que os hábitos pesam pouco na previsão. Campos em branco não geram alerta nem elogio.

### Contrato de entrada (`api/main.py::Entrada`)
Os nomes dos campos são as colunas do dataset. `extra="forbid"`: campo desconhecido é recusado.

| Campo | Tipo | Obrigatório | Faixa / valores |
|---|---|---|---|
| `Gender` | categoria | sim | `Female`, `Male` |
| `Age` | número | sim | 18 a 61 anos (o treino começa em 14, mas o IMC adulto não vale para menores de 18) |
| `Height` | número | sim | 1,45 a 1,98 m |
| `Weight` | número | sim | 39 a 161 kg |
| `family_history_with_overweight` | categoria | sim | `no`, `yes` |
| `FAVC`, `SMOKE`, `SCC` | categoria | não | `no`, `yes` |
| `CAEC`, `CALC` | categoria | não | `no`, `Sometimes`, `Frequently`, `Always` |
| `MTRANS` | categoria | não | `Automobile`, `Bike`, `Motorbike`, `Public_Transportation`, `Walking` |
| `FCVC`, `CH2O` | número | não | 1 a 3 |
| `NCP` | número | não | 1 a 4 |
| `FAF` | número | não | 0 a 3 |
| `TUE` | número | não | 0 a 2 |

As faixas vêm do mínimo e do máximo registrados em `models/modelo.json`; as categorias são só as vistas no treino. Campos opcionais em branco (`null`) são preenchidos pelo imputador do pipeline (mediana ou moda do treino).

### Testes (`tests/test_api.py`)
`python -m pytest tests -q` → 25 testes passando.

| Caso | Exemplo | Esperado |
|---|---|---|
| Entrada válida | todos os campos dentro da faixa | 200 + previsão + versão |
| Opcional em branco | `CALC: null`, `FAF: null`, `MTRANS: null` | 200 |
| Fora da faixa | `Age: 230`, `Height: 2.5`, `Weight: -3`, `FAF: 7` | 422 com o nome do campo |
| Categoria desconhecida | `Gender: "Outro"`, `MTRANS: "Helicopter"` | 422 |
| Obrigatório faltando | sem `Weight` | 422 |
| Extras | campo desconhecido (422), erro em português, `/modelo`, fatores do modelo, fatores de atenção, pontos positivos, orientações para toda classificação | — |

Também dá para testar no navegador: `http://localhost:8000/docs` → `POST /predict` → *Try it out*.

### Interface (`app/app.py`)
- Rótulos em português e com unidade, listas no lugar de texto livre e valores iniciais realistas.
- Perguntas de hábitos aceitam “Prefiro não responder” (o campo vai como `null`).
- Resultado em três partes: classificação (em frase, com confiança em % e IMC), fatores que merecem atenção (cada um com sua orientação) e orientações gerais. O aviso aparece sempre.
- Se o modelo e a faixa de IMC discordarem, a interface avisa.
- API fora do ar: mensagem amigável, sem *traceback*. Erro 422: aviso por campo, com o nome em português.
- Tudo em português: a API traduz as mensagens de erro de validação e o `.streamlit/config.toml` esconde o menu do Streamlit, que é em inglês.

## 6. Limitações e uso responsável

### Para quem o modelo **não** deve ser usado
Menores de 18 anos (o IMC adulto não se aplica e o treino começa aos 15), pessoas fora das faixas de idade, altura e peso registradas em `models/modelo.json`, atletas, gestantes e idosos (o IMC não distingue gordura de músculo ou gestação), e populações diferentes da amostra (México, Peru e Colômbia, ~77% de dados sintéticos). Não serve como diagnóstico. A API aceita apenas idade a partir de 18 anos.

### Colunas sensíveis e como foram tratadas
`Gender` (sexo) e dados de saúde (peso, altura, hábitos) estão no modelo porque são as entradas do dataset original e porque o IMC depende de peso e altura. Não há renda, raça ou localização. A API não grava nem registra o que o usuário envia, e a interface não salva nada.

### Aviso e encaminhamento
Toda resposta da API traz o campo `aviso` (apoio à reflexão, não diagnóstico), e a interface sempre o mostra. A interface indica a UBS/SUS, médico(a) ou nutricionista, o Disque Saúde 136 para quem quer parar de fumar e o CVV (188) para quem sente sofrimento com comida ou com o corpo.

### Limitação observada na aplicação
Com peso e altura de faixa normal (IMC entre 22 e 25) e os hábitos em branco, o modelo costuma responder “Sobrepeso nível I” (confiança de 95%). É o mesmo ponto fraco visto na E3: a árvore aproxima peso/altura² em degraus, e o recall de “Peso normal” é o segundo pior (0,877). A interface mostra o IMC e avisa quando ele discorda do modelo. Uma próxima versão deveria incluir o IMC como entrada.

### O que faríamos diferente
- Incluir o IMC como entrada ou usar um modelo que trate peso/altura² diretamente, reduzindo os erros na faixa de peso normal.
- Escolher `max_depth=8`, que ficou a menos de um desvio do melhor e é mais conservador.
- Treinar com dados reais de adultos brasileiros, em vez de uma amostra majoritariamente sintética de outros países.
