import numpy as np

NOMES_CAMPOS = {
    "Gender": "Sexo",
    "Age": "Idade",
    "Height": "Altura",
    "Weight": "Peso",
    "family_history_with_overweight": "Histórico familiar de sobrepeso",
    "FAVC": "Alimentos muito calóricos",
    "FCVC": "Verduras e legumes",
    "NCP": "Refeições por dia",
    "CAEC": "Beliscar entre as refeições",
    "SMOKE": "Fumo",
    "CH2O": "Água por dia",
    "SCC": "Controle de calorias",
    "FAF": "Atividade física",
    "TUE": "Tempo de telas",
    "CALC": "Bebida alcoólica",
    "MTRANS": "Meio de transporte",
}


def _coluna_original(nome_transformado, colunas):
    """'num__Weight' -> 'Weight'; 'cat__CAEC_Sometimes' -> 'CAEC'."""
    nome = nome_transformado.split("__", 1)[-1]
    candidatas = [c for c in colunas if nome == c or nome.startswith(c + "_")]
    return max(candidatas, key=len) if candidatas else nome


def fatores_do_modelo(pipeline, linha, respondidos):
    """Perguntas usadas no caminho da árvore, na ordem em que foram consultadas.

    ``linha`` é o DataFrame de uma linha já limpo e reordenado, como vai ao
    pipeline. ``respondidos`` é o conjunto de campos que o usuário preencheu;
    os demais foram completados pelo imputador (valor mais comum do treino).
    """
    pre = pipeline.named_steps["pre"]
    arvore = pipeline.named_steps["modelo"]
    nomes = pre.get_feature_names_out()
    X = pre.transform(linha)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    vistos = []
    for no in arvore.decision_path(X).indices:
        indice = arvore.tree_.feature[no]
        if indice < 0:
            continue
        coluna = _coluna_original(nomes[indice], linha.columns)
        if coluna not in vistos:
            vistos.append(coluna)

    return [
        {
            "campo": c,
            "nome": NOMES_CAMPOS.get(c, c),
            "respondido": c in respondidos,
        }
        for c in vistos
    ]


def _fator(campo, motivo, orientacao):
    return {
        "campo": campo,
        "fator": NOMES_CAMPOS[campo],
        "motivo": motivo,
        "orientacao": orientacao,
    }


def avaliar_habitos(e):
    """Recebe o dicionário de entrada da API e devolve (atencao, positivos).

    Campos em branco (None) não geram nem alerta nem elogio.
    """
    atencao, positivos = [], []

    if e.get("family_history_with_overweight") == "yes":
        atencao.append(_fator(
            "family_history_with_overweight",
            "Há casos de sobrepeso na família. Isso não se muda, mas aumenta a chance de ganho de peso.",
            "Acompanhe seu peso e faça consultas de rotina na UBS, mesmo sem sintomas.",
        ))

    if e.get("FAVC") == "yes":
        atencao.append(_fator(
            "FAVC",
            "Você come alimentos muito calóricos com frequência.",
            "Prefira comida de verdade (arroz, feijão, legumes, frutas, ovos, carnes) e deixe "
            "ultraprocessados, frituras e refrigerantes para ocasiões especiais.",
        ))
    elif e.get("FAVC") == "no":
        positivos.append("Evita alimentos muito calóricos no dia a dia.")

    if e.get("FCVC") is not None:
        if e["FCVC"] < 1.5:
            atencao.append(_fator(
                "FCVC",
                "Verduras e legumes quase nunca aparecem nas suas refeições.",
                "Tente incluir ao menos um tipo de verdura ou legume no almoço e no jantar; "
                "os da estação costumam ser mais baratos.",
            ))
        elif e["FCVC"] < 2.5:
            atencao.append(_fator(
                "FCVC",
                "Verduras e legumes aparecem só às vezes nas suas refeições.",
                "Aumente aos poucos: metade do prato com verduras e legumes é uma boa referência.",
            ))
        else:
            positivos.append("Come verduras e legumes em todas as refeições.")

    if e.get("NCP") is not None and e["NCP"] < 1.5:
        atencao.append(_fator(
            "NCP",
            "Você faz só uma refeição principal por dia.",
            "Refeições em horários regulares ajudam a evitar fome excessiva e beliscos. "
            "Coma com calma, sem telas, e de preferência acompanhado(a).",
        ))

    if e.get("CAEC") in ("Frequently", "Always"):
        atencao.append(_fator(
            "CAEC",
            "Você belisca entre as refeições com frequência.",
            "Planeje os lanches: frutas, castanhas ou iogurte natural no lugar de biscoitos e salgadinhos.",
        ))
    elif e.get("CAEC") == "no":
        positivos.append("Não costuma beliscar entre as refeições.")

    if e.get("CH2O") is not None:
        if e["CH2O"] < 1.5:
            atencao.append(_fator(
                "CH2O",
                "Você bebe menos de 1 litro de água por dia.",
                "Deixe uma garrafa por perto e beba ao longo do dia; prefira água a sucos "
                "industrializados e refrigerantes.",
            ))
        elif e["CH2O"] >= 2.5:
            positivos.append("Bebe mais de 2 litros de água por dia.")

    if e.get("FAF") is not None:
        if e["FAF"] < 0.5:
            atencao.append(_fator(
                "FAF",
                "Você não pratica atividade física.",
                "A OMS recomenda para adultos de 150 a 300 minutos por semana de atividade "
                "moderada, como caminhada rápida. Comece com 10 minutos por dia e aumente aos poucos.",
            ))
        elif e["FAF"] < 1.5:
            atencao.append(_fator(
                "FAF",
                "Você pratica atividade física 1 a 2 dias por semana, abaixo do recomendado.",
                "Tente chegar a 150 minutos por semana (por exemplo, 30 minutos em 5 dias). "
                "Qualquer movimento conta: escada, caminhada, dança, pedalar.",
            ))
        else:
            positivos.append("Pratica atividade física vários dias por semana.")

    if e.get("TUE") is not None:
        if e["TUE"] >= 1.5:
            atencao.append(_fator(
                "TUE",
                "Você passa mais de 5 horas por dia em celular, computador ou TV.",
                "Levante-se e se movimente um pouco a cada hora sentado(a); evite comer em frente às telas.",
            ))
        elif e["TUE"] < 0.5:
            positivos.append("Passa pouco tempo por dia em telas.")

    if e.get("CALC") in ("Frequently", "Always"):
        atencao.append(_fator(
            "CALC",
            "Você consome bebida alcoólica com frequência.",
            "Bebidas alcoólicas têm muitas calorias e, segundo a OMS, nenhuma quantidade é "
            "totalmente segura. Reduza a frequência e a quantidade.",
        ))
    elif e.get("CALC") == "no":
        positivos.append("Não consome bebida alcoólica.")

    if e.get("SMOKE") == "yes":
        atencao.append(_fator(
            "SMOKE",
            "Você fuma.",
            "O SUS oferece tratamento gratuito para parar de fumar. Informe-se na UBS ou pelo Disque Saúde 136.",
        ))
    elif e.get("SMOKE") == "no":
        positivos.append("Não fuma.")

    transporte = e.get("MTRANS")
    if transporte in ("Automobile", "Motorbike") and (e.get("FAF") is None or e["FAF"] < 1.5):
        atencao.append(_fator(
            "MTRANS",
            "Você se desloca principalmente de carro ou moto e se exercita pouco.",
            "Quando der, troque trechos curtos por caminhada ou bicicleta, ou desça um ponto antes.",
        ))
    elif transporte in ("Walking", "Bike"):
        positivos.append("Se desloca a pé ou de bicicleta.")

    if e.get("SCC") == "yes":
        positivos.append("Presta atenção ao que come.")

    return atencao, positivos


ORIENTACOES_POR_CLASSE = {
    "Insufficient_Weight": [
        "Peso abaixo do esperado pode indicar alimentação insuficiente ou outro problema de "
        "saúde. Procure avaliação na UBS ou com um(a) nutricionista.",
        "Não pule refeições e inclua alimentos nutritivos, como feijão, ovos, leite, frutas e castanhas.",
    ],
    "Normal_Weight": [
        "Continue com os hábitos que estão funcionando e acompanhe seu peso de tempos em tempos.",
    ],
    "Overweight_Level_I": [
        "Pequenas mudanças que você consegue manter valem mais do que dietas rápidas.",
        "Uma consulta na UBS ajuda a acompanhar peso, pressão e exames.",
    ],
    "Overweight_Level_II": [
        "Seu perfil está perto da faixa de obesidade: vale começar as mudanças agora.",
        "Procure a UBS para acompanhamento com a equipe de saúde.",
    ],
    "Obesity_Type_I": [
        "A obesidade é uma doença crônica e tem tratamento gratuito no SUS. Procure a UBS "
        "para acompanhamento com médico(a) e nutricionista.",
        "Evite dietas muito restritivas ou remédios sem orientação profissional.",
    ],
    "Obesity_Type_II": [
        "A obesidade é uma doença crônica e tem tratamento gratuito no SUS. Procure a UBS "
        "para acompanhamento com médico(a) e nutricionista.",
        "Evite dietas muito restritivas ou remédios sem orientação profissional.",
    ],
    "Obesity_Type_III": [
        "Procure atendimento de saúde o quanto antes: a UBS pode encaminhar você para "
        "acompanhamento especializado, gratuito pelo SUS.",
        "Evite dietas muito restritivas ou remédios sem orientação profissional.",
    ],
}


def orientacoes_por_classe(classe):
    return list(ORIENTACOES_POR_CLASSE.get(classe, []))
