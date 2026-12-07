import json
import sys
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.limpeza import limpar  # noqa: E402
from src.orientacoes import avaliar_habitos, fatores_do_modelo, orientacoes_por_classe  # noqa: E402

PIPELINE = joblib.load(RAIZ / 'models' / 'pipeline.joblib')
META = json.loads((RAIZ / 'models' / 'modelo.json').read_text(encoding='utf-8'))
COLUNAS = list(META['entradas'])

AVISO = (
    'Resultado educativo, gerado por um modelo treinado com dados do México, Peru e '
    'Colômbia (cerca de 77% sintéticos). É apoio à reflexão, não diagnóstico: o modelo '
    'reproduz faixas de IMC e não vale para menores de 18 anos, gestantes, atletas e '
    'idosos. Para uma avaliação de verdade, procure um médico, nutricionista ou a '
    'Unidade Básica de Saúde (UBS) mais próxima.'
)

ROTULOS = {
    'Insufficient_Weight': 'Peso insuficiente',
    'Normal_Weight': 'Peso normal',
    'Overweight_Level_I': 'Sobrepeso nível I',
    'Overweight_Level_II': 'Sobrepeso nível II',
    'Obesity_Type_I': 'Obesidade tipo I',
    'Obesity_Type_II': 'Obesidade tipo II',
    'Obesity_Type_III': 'Obesidade tipo III',
}

app = FastAPI(title='Obesify API', version=META['versao'],
              description='Classificação educativa do estado nutricional a partir de perfil e hábitos. ' + AVISO)

app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


SimNao = Literal['no', 'yes']
Frequencia = Literal['no', 'Sometimes', 'Frequently', 'Always']


class Entrada(BaseModel):
    """Os nomes são as colunas do dataset da UCI. As faixas vêm de models/modelo.json
    (mínimo e máximo vistos no treino); a idade começa em 18 porque o IMC adulto
    não se aplica a menores. As categorias são só as vistas no treino. Campos
    Optional podem ficar em branco: o imputador do pipeline preenche.
    """
    model_config = ConfigDict(extra='forbid')

    Gender: Literal['Female', 'Male'] = Field(..., description='Sexo', examples=['Female'])
    Age: float = Field(..., ge=18, le=61, description='Idade em anos', examples=[24])
    Height: float = Field(..., ge=1.45, le=1.98, description='Altura em metros', examples=[1.65])
    Weight: float = Field(..., ge=39, le=161, description='Peso em kg', examples=[58.0])
    family_history_with_overweight: SimNao = Field(..., description='Algum familiar tem ou teve sobrepeso?', examples=['yes'])

    FAVC: Optional[SimNao] = Field(None, description='Come alimentos muito calóricos com frequência?', examples=['yes'])
    FCVC: Optional[float] = Field(None, ge=1, le=3, description='Verduras nas refeições: 1=nunca, 2=às vezes, 3=sempre', examples=[2])
    NCP: Optional[float] = Field(None, ge=1, le=4, description='Refeições principais por dia (1 a 4)', examples=[3])
    CAEC: Optional[Frequencia] = Field(None, description='Belisca entre as refeições?', examples=['Sometimes'])
    SMOKE: Optional[SimNao] = Field(None, description='Fuma?', examples=['no'])
    CH2O: Optional[float] = Field(None, ge=1, le=3, description='Água por dia: 1=<1 L, 2=1–2 L, 3=>2 L', examples=[2])
    SCC: Optional[SimNao] = Field(None, description='Controla as calorias que consome?', examples=['no'])
    FAF: Optional[float] = Field(None, ge=0, le=3, description='Atividade física: 0=nenhuma, 1=1–2, 2=2–4, 3=4–5 dias por semana', examples=[1])
    TUE: Optional[float] = Field(None, ge=0, le=2, description='Telas por dia: 0=0–2 h, 1=3–5 h, 2=>5 h', examples=[1])
    CALC: Optional[Frequencia] = Field(None, description='Consome bebida alcoólica?', examples=['Sometimes'])
    MTRANS: Optional[Literal['Automobile', 'Bike', 'Motorbike', 'Public_Transportation', 'Walking']] = Field(
        None, description='Meio de transporte mais usado', examples=['Public_Transportation'])


class FatorModelo(BaseModel):
    campo: str
    nome: str = Field(..., description='Nome da pergunta em português')
    respondido: bool = Field(..., description='False: ficou em branco e o modelo usou o valor mais comum do treino')


class FatorAtencao(BaseModel):
    campo: str
    fator: str = Field(..., description='Nome do fator em português')
    motivo: str = Field(..., description='Por que merece atenção, a partir da resposta')
    orientacao: str = Field(..., description='Orientação educativa')


class Saida(BaseModel):
    previsao: str = Field(..., description='Classe prevista (nome usado no treino)')
    rotulo: str = Field(..., description='Classificação estimada do estado nutricional, em português')
    confianca: float = Field(..., description='Probabilidade da classe prevista (0 a 1)')
    probabilidades: dict[str, float]
    imc: float = Field(..., description='IMC calculado a partir de peso e altura')
    fatores_modelo: list[FatorModelo] = Field(..., description='Perguntas que o modelo usou para chegar à classificação')
    fatores_atencao: list[FatorAtencao] = Field(..., description='Respostas que merecem atenção (regras educativas, não o modelo)')
    pontos_positivos: list[str] = Field(..., description='Hábitos informados que já ajudam')
    orientacoes: list[str] = Field(..., description='Orientações educativas para a classificação estimada')
    modelo: str
    aviso: str


def _numero(valor):
    """61.0 -> '61'; 1.45 -> '1,45'."""
    return f'{valor:g}'.replace('.', ',')


def _mensagem(erro):
    tipo, ctx = erro['type'], erro.get('ctx') or {}
    if tipo == 'missing':
        return 'campo obrigatório'
    if tipo == 'extra_forbidden':
        return 'campo desconhecido, não é aceito'
    if tipo == 'greater_than_equal':
        return f"deve ser maior ou igual a {_numero(ctx['ge'])}"
    if tipo == 'less_than_equal':
        return f"deve ser menor ou igual a {_numero(ctx['le'])}"
    if tipo == 'literal_error':
        return f"valor não aceito; use {ctx.get('expected', '').replace(' or ', ' ou ')}"
    if tipo in ('float_parsing', 'float_type', 'int_parsing', 'int_type'):
        return 'deve ser um número'
    if tipo == 'string_type':
        return 'deve ser um texto'
    if tipo in ('json_invalid', 'model_attributes_type', 'dict_type'):
        return 'o corpo da requisição deve ser um JSON válido'
    return 'valor inválido'


@app.exception_handler(RequestValidationError)
async def erro_de_validacao(_: Request, exc: RequestValidationError):
    """Erro 422 com a mesma estrutura do FastAPI, mas mensagens em português."""
    detalhes = [{**erro, 'msg': _mensagem(erro)} for erro in exc.errors()]
    return JSONResponse(status_code=422, content={'detail': jsonable_encoder(detalhes)})


@app.get('/health')
def health():
    """Responde se a API está no ar e qual modelo está carregado."""
    return {'status': 'ok', 'modelo': META['versao']}


@app.get('/modelo')
def modelo():
    """Informações públicas do modelo: algoritmo, métricas e entradas esperadas."""
    return {k: META[k] for k in ('versao', 'algoritmo', 'metrica', 'cv', 'teste', 'classes', 'entradas')}


@app.post('/predict', response_model=Saida)
def predict(entrada: Entrada):
    respostas = entrada.model_dump()
    linha = limpar(pd.DataFrame([respostas])).reindex(columns=COLUNAS)
    linha = linha.astype(object).where(linha.notna(), np.nan)
    probs = PIPELINE.predict_proba(linha)[0]
    classe = str(PIPELINE.classes_[probs.argmax()])
    respondidos = {campo for campo, valor in respostas.items() if valor is not None}
    atencao, positivos = avaliar_habitos(respostas)
    return {
        'previsao': classe,
        'rotulo': ROTULOS.get(classe, classe),
        'confianca': round(float(probs.max()), 3),
        'probabilidades': {str(c): round(float(p), 3) for c, p in zip(PIPELINE.classes_, probs)},
        'imc': round(entrada.Weight / entrada.Height ** 2, 1),
        'fatores_modelo': fatores_do_modelo(PIPELINE, linha, respondidos),
        'fatores_atencao': atencao,
        'pontos_positivos': positivos,
        'orientacoes': orientacoes_por_classe(classe),
        'modelo': META['versao'],
        'aviso': AVISO,
    }
