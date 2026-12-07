import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import META, app  # noqa: E402

cliente = TestClient(app)
VALIDO = {
    'Gender': 'Female', 'Age': 24, 'Height': 1.65, 'Weight': 58.0,
    'family_history_with_overweight': 'yes', 'FAVC': 'yes', 'FCVC': 2, 'NCP': 3,
    'CAEC': 'Sometimes', 'SMOKE': 'no', 'CH2O': 2, 'SCC': 'no', 'FAF': 1, 'TUE': 1,
    'CALC': 'Sometimes', 'MTRANS': 'Public_Transportation',
}
OBRIGATORIOS = ['Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight']


def campos_com_erro(r):
    return {erro['loc'][-1] for erro in r.json()['detail']}


def test_health():
    r = cliente.get('/health')
    assert r.status_code == 200 and r.json()['status'] == 'ok'


def test_entrada_valida_responde_com_versao():
    r = cliente.post('/predict', json=VALIDO)
    assert r.status_code == 200
    res = r.json()
    assert res['modelo'] == META['versao'] and res['aviso']
    assert res['previsao'] in META['classes'] and res['rotulo']
    assert 0 <= res['confianca'] <= 1
    assert res['imc'] == pytest.approx(58 / 1.65 ** 2, abs=0.05)


def test_campo_opcional_em_branco():
    r = cliente.post('/predict', json={**VALIDO, 'CALC': None, 'FAF': None, 'MTRANS': None})
    assert r.status_code == 200


def test_so_obrigatorios():
    r = cliente.post('/predict', json={c: VALIDO[c] for c in OBRIGATORIOS})
    assert r.status_code == 200


@pytest.mark.parametrize('campo, valor', [('Age', 230), ('Age', 15), ('Height', 2.5), ('Weight', -3), ('FAF', 7)])
def test_fora_da_faixa_volta_422(campo, valor):
    r = cliente.post('/predict', json={**VALIDO, campo: valor})
    assert r.status_code == 422 and campo in campos_com_erro(r)


@pytest.mark.parametrize('campo, valor', [('Gender', 'Outro'), ('MTRANS', 'Helicopter'), ('CAEC', 'sempre')])
def test_categoria_desconhecida_volta_422(campo, valor):
    r = cliente.post('/predict', json={**VALIDO, campo: valor})
    assert r.status_code == 422 and campo in campos_com_erro(r)


def test_campo_obrigatorio_faltando_volta_422():
    sem_peso = {k: v for k, v in VALIDO.items() if k != 'Weight'}
    r = cliente.post('/predict', json=sem_peso)
    assert r.status_code == 422 and 'Weight' in campos_com_erro(r)


def test_campo_desconhecido_volta_422():
    r = cliente.post('/predict', json={**VALIDO, 'BMI': 21.3})
    assert r.status_code == 422 and 'BMI' in campos_com_erro(r)


def test_erro_422_em_portugues():
    r = cliente.post('/predict', json={k: v for k, v in VALIDO.items() if k != 'Weight'})
    assert r.json()['detail'][0]['msg'] == 'campo obrigatório'


def test_modelo():
    r = cliente.get('/modelo')
    assert r.status_code == 200 and set(r.json()['entradas']) == set(VALIDO)


def test_fatores_do_modelo_incluem_peso_e_altura():
    res = cliente.post('/predict', json=VALIDO).json()
    campos = [f['campo'] for f in res['fatores_modelo']]
    assert campos[0] == 'Weight' and 'Height' in campos
    assert all(f['respondido'] for f in res['fatores_modelo'])


def test_fator_nao_respondido_e_marcado():
    res = cliente.post('/predict', json={c: VALIDO[c] for c in OBRIGATORIOS}).json()
    habitos = [f for f in res['fatores_modelo'] if f['campo'] not in OBRIGATORIOS]
    assert all(not f['respondido'] for f in habitos)


def test_habitos_de_risco_geram_fatores_de_atencao():
    entrada = {**VALIDO, 'FAF': 0, 'SMOKE': 'yes', 'CH2O': 1, 'TUE': 2, 'CALC': 'Frequently'}
    res = cliente.post('/predict', json=entrada).json()
    campos = {f['campo'] for f in res['fatores_atencao']}
    assert {'FAF', 'SMOKE', 'CH2O', 'TUE', 'CALC'} <= campos
    assert all(f['motivo'] and f['orientacao'] for f in res['fatores_atencao'])


def test_habitos_saudaveis_geram_pontos_positivos():
    entrada = {**VALIDO, 'family_history_with_overweight': 'no', 'FAVC': 'no', 'FCVC': 3, 'CAEC': 'no',
               'CH2O': 3, 'FAF': 3, 'TUE': 0, 'CALC': 'no', 'SMOKE': 'no', 'MTRANS': 'Walking'}
    res = cliente.post('/predict', json=entrada).json()
    assert res['fatores_atencao'] == []
    assert len(res['pontos_positivos']) >= 8


def test_sem_habitos_nao_inventa_fatores():
    entrada = {**{c: VALIDO[c] for c in OBRIGATORIOS}, 'family_history_with_overweight': 'no'}
    res = cliente.post('/predict', json=entrada).json()
    assert res['fatores_atencao'] == [] and res['pontos_positivos'] == []


@pytest.mark.parametrize('peso', [45, 60, 95, 150])
def test_toda_classificacao_traz_orientacoes(peso):
    res = cliente.post('/predict', json={**VALIDO, 'Weight': peso}).json()
    assert res['orientacoes']
