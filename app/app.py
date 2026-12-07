import os

import requests
import streamlit as st

API = os.getenv('API_URL', 'http://localhost:8000')

NAO_INFORMAR = 'Prefiro não responder'
SEXO = {'Female': 'Feminino', 'Male': 'Masculino'}
SIM_NAO = {'no': 'Não', 'yes': 'Sim'}
FREQUENCIA = {'no': 'Nunca', 'Sometimes': 'Às vezes', 'Frequently': 'Frequentemente', 'Always': 'Sempre'}
VERDURAS = {1: 'Nunca', 2: 'Às vezes', 3: 'Sempre'}
REFEICOES = {1: '1', 2: '2', 3: '3', 4: 'Mais de 3'}
AGUA = {1: 'Menos de 1 litro', 2: 'De 1 a 2 litros', 3: 'Mais de 2 litros'}
ATIVIDADE = {0: 'Nenhum dia', 1: '1 a 2 dias', 2: '2 a 4 dias', 3: '4 a 5 dias'}
TELAS = {0: 'Até 2 horas', 1: 'De 3 a 5 horas', 2: 'Mais de 5 horas'}
TRANSPORTE = {'Public_Transportation': 'Transporte público', 'Automobile': 'Carro', 'Walking': 'A pé',
              'Bike': 'Bicicleta', 'Motorbike': 'Moto'}

NOMES = {
    'Gender': 'Sexo', 'Age': 'Idade', 'Height': 'Altura', 'Weight': 'Peso',
    'family_history_with_overweight': 'Histórico familiar', 'FAVC': 'Alimentos calóricos',
    'FCVC': 'Verduras', 'NCP': 'Refeições', 'CAEC': 'Beliscar entre as refeições',
    'SMOKE': 'Fumo', 'CH2O': 'Água', 'SCC': 'Controle de calorias',
    'FAF': 'Atividade física', 'TUE': 'Telas', 'CALC': 'Bebida alcoólica', 'MTRANS': 'Transporte',
}

MENSAGENS = {
    'Insufficient_Weight': ('Peso abaixo do esperado', 'O perfil informado se parece com o de pessoas com peso insuficiente para a altura.', 'warning'),
    'Normal_Weight': ('Peso adequado', 'O perfil informado se parece com o de pessoas com peso adequado para a altura.', 'success'),
    'Overweight_Level_I': ('Sobrepeso (nível I)', 'O perfil informado se parece com o de pessoas com sobrepeso leve.', 'warning'),
    'Overweight_Level_II': ('Sobrepeso (nível II)', 'O perfil informado se parece com o de pessoas com sobrepeso, já perto da faixa de obesidade.', 'warning'),
    'Obesity_Type_I': ('Obesidade (grau I)', 'O perfil informado se parece com o de pessoas com obesidade grau I.', 'error'),
    'Obesity_Type_II': ('Obesidade (grau II)', 'O perfil informado se parece com o de pessoas com obesidade grau II.', 'error'),
    'Obesity_Type_III': ('Obesidade (grau III)', 'O perfil informado se parece com o de pessoas com obesidade grau III.', 'error'),
}

CORTES_IMC = [(18.5, 'Insufficient_Weight'), (24.9, 'Normal_Weight'), (27.0, 'Overweight_Level_I'),
              (29.9, 'Overweight_Level_II'), (34.4, 'Obesity_Type_I'), (39.3, 'Obesity_Type_II')]


def classe_pelo_imc(imc):
    for corte, classe in CORTES_IMC:
        if imc < corte:
            return classe
    return 'Obesity_Type_III'


def opcional(rotulo, opcoes, ajuda=None):
    """Lista com 'Prefiro não responder' no topo; devolve None nesse caso."""
    return st.selectbox(rotulo, [None, *opcoes], help=ajuda,
                        format_func=lambda v: NAO_INFORMAR if v is None else opcoes[v])


st.set_page_config(page_title='Obesify', page_icon='🍎', layout='centered')
st.title('Obesify')
st.write('Responda algumas perguntas sobre você e seus hábitos. O Obesify estima a classificação do seu '
         'estado nutricional, aponta os fatores do seu perfil que merecem atenção e traz orientações '
         'educativas. **Nada do que você digitar é guardado.**')
st.info('Resultado **educativo**, não diagnóstico. Não use se você tiver menos de 18 anos, estiver '
        'gestante, for atleta ou idoso(a).', icon='ℹ️')

with st.form('formulario', enter_to_submit=False):
    st.subheader('Sobre você')
    col1, col2 = st.columns(2)
    sexo = col1.selectbox('Sexo', list(SEXO), format_func=SEXO.get)
    idade = col2.number_input('Idade (anos)', min_value=18, max_value=61, value=25, step=1)
    altura = col1.number_input('Altura (metros)', min_value=1.45, max_value=1.98, value=1.68, step=0.01, format='%.2f')
    peso = col2.number_input('Peso (kg)', min_value=39.0, max_value=161.0, value=65.0, step=0.5, format='%.1f')
    historico = st.radio('Alguém da sua família tem ou teve sobrepeso?', list(SIM_NAO), format_func=SIM_NAO.get,
                         horizontal=True)

    st.subheader('Seus hábitos')
    st.caption('Quanto mais perguntas você responder, mais completas ficam as orientações.')
    col3, col4 = st.columns(2)
    with col3:
        favc = opcional('Come alimentos muito calóricos com frequência?', SIM_NAO, 'Frituras, doces, fast food, refrigerante.')
        fcvc = opcional('Come verduras e legumes nas refeições?', VERDURAS)
        ncp = opcional('Quantas refeições principais faz por dia?', REFEICOES)
        caec = opcional('Belisca entre as refeições?', FREQUENCIA)
        ch2o = opcional('Quanta água bebe por dia?', AGUA)
        scc = opcional('Acompanha as calorias que consome?', SIM_NAO)
    with col4:
        faf = opcional('Quantos dias por semana pratica atividade física?', ATIVIDADE)
        tue = opcional('Quanto tempo por dia passa em celular, computador ou TV?', TELAS)
        calc = opcional('Consome bebida alcoólica?', FREQUENCIA)
        smoke = opcional('Fuma?', SIM_NAO)
        mtrans = opcional('Como costuma se locomover?', TRANSPORTE)

    enviar = st.form_submit_button('Ver resultado', type='primary', width='stretch')

if enviar:
    dados = {'Gender': sexo, 'Age': int(idade), 'Height': altura, 'Weight': peso,
             'family_history_with_overweight': historico,
             'FAVC': favc, 'FCVC': fcvc, 'NCP': ncp, 'CAEC': caec, 'SMOKE': smoke, 'CH2O': ch2o,
             'SCC': scc, 'FAF': faf, 'TUE': tue, 'CALC': calc, 'MTRANS': mtrans}
    try:
        r = requests.post(f'{API}/predict', json=dados, timeout=10)
    except requests.RequestException:
        st.error('Não foi possível falar com o serviço de previsão agora. Verifique se a API está no ar '
                 '(`uvicorn api.main:app`) e tente de novo.')
        st.stop()

    if r.status_code == 422:
        st.warning('Alguma resposta está fora do que o modelo aceita. Confira:')
        for erro in r.json().get('detail', []):
            campo = erro['loc'][-1]
            msg = 'escolha uma das opções da lista' if erro.get('type') == 'literal_error' else erro['msg']
            st.warning(f"**{NOMES.get(campo, campo)}**: {msg}")
        st.stop()
    if r.status_code != 200:
        st.error('O serviço de previsão teve um problema. Tente de novo em instantes.')
        st.stop()
    res = r.json()

    st.header('1. Classificação estimada')
    titulo, texto, estilo = MENSAGENS.get(res['previsao'], (res['rotulo'], '', 'info'))
    getattr(st, estilo)(f'### {titulo}\n{texto}')
    col5, col6 = st.columns(2)
    col5.progress(res['confianca'], text=f"Confiança do modelo: {res['confianca']:.0%}")
    col6.metric('Seu IMC (peso ÷ altura²)', f"{res['imc']:.1f}".replace('.', ','))
    faixa_imc = classe_pelo_imc(res['imc'])
    if faixa_imc != res['previsao']:
        st.info(f"Pelo IMC, a faixa seria **{MENSAGENS[faixa_imc][0].lower()}**. Quando o modelo e o IMC "
                'discordam, o resultado costuma estar numa faixa vizinha: considere as duas.')

    usados = [f['nome'] + ('' if f['respondido'] else ' (não respondido)') for f in res['fatores_modelo']]
    st.caption('Para chegar a esta classificação, o modelo consultou: ' + ', '.join(usados) + '. '
               'Perguntas não respondidas foram completadas com a resposta mais comum entre as pessoas do estudo.')

    st.header('2. Fatores do seu perfil que merecem atenção')
    if res['fatores_atencao']:
        for fator in res['fatores_atencao']:
            with st.container(border=True):
                st.markdown(f"**{fator['fator']}** · {fator['motivo']}")
                st.markdown(f"💡 {fator['orientacao']}")
    else:
        st.write('Nenhum dos hábitos informados chamou atenção.')
    if res['pontos_positivos']:
        st.markdown('**O que você já faz bem:**\n' + '\n'.join(f'- {p}' for p in res['pontos_positivos']))
    nao_respondidas = [NOMES[c] for c, v in dados.items() if v is None]
    if nao_respondidas:
        st.caption('Sem resposta, não avaliamos: ' + ', '.join(nao_respondidas).lower() + '.')

    st.header('3. Orientações')
    for orientacao in res['orientacoes']:
        st.markdown(f'- {orientacao}')
    st.caption('Os fatores e orientações vêm de recomendações públicas de saúde (Guia Alimentar para a '
               'População Brasileira e OMS), não do modelo: no estudo, os hábitos pesaram pouco na '
               'classificação, que depende principalmente de peso e altura.')

    st.warning(res['aviso'], icon='⚠️')
    st.caption(f"Modelo {res['modelo']}")

with st.expander('Sobre o Obesify e seus limites'):
    st.markdown("""
- **Dados de origem:** dataset *Estimation of Obesity Levels Based on Eating Habits and Physical
  Condition* (UCI), com pessoas de 14 a 61 anos do México, Peru e Colômbia; cerca de 77% dos
  registros são sintéticos.
- **Como funciona:** uma árvore de decisão acerta cerca de 93% das faixas no teste. Quase todos os
  erros são entre faixas vizinhas.
- **Para quem não usar:** menores de 18 anos, gestantes, atletas e idosos (o IMC não distingue gordura
  de músculo ou gestação), e pessoas fora das faixas de idade, altura e peso do formulário.
- **Privacidade:** o que você digita vai só para a API, que responde e não grava nada.
- **Onde buscar apoio:** Unidade Básica de Saúde (UBS) do SUS, médico(a) ou nutricionista. Se você
  sente sofrimento com comida ou com o corpo, o CVV atende 24 h pelo telefone 188.
""")
