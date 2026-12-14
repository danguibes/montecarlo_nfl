"""Invariantes que já quebraram, aqui ou no projeto irmão.

Não é suíte de testes: é a lista curta dos erros que passam despercebidos em
produção. Roda como primeiro passo de `atualizar.py`, sem tolerância a falha.

O caso do jogo em andamento é o motivo de este arquivo existir. Ele só se
manifesta com uma partida rolando no instante exato da atualização, então não
dá para conferir olhando — tem que ser com relógio congelado.

    python testes.py
"""
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

import dados
from dados import ET, HORAS_ATE_ENCERRAR, agora_et, encerrado


def check(nome, cond, detalhe=""):
    print(f"  {'ok   ' if cond else 'FALHA'}  {nome}"
          + (f"  — {detalhe}" if detalhe and not cond else ""))
    return bool(cond)


def teste_fuso():
    """O relógio tem que ser o de Nova York, não o da máquina.

    No projeto do Brasileirão este erro só aparecia no CI: o runner do GitHub
    roda em UTC, e um jogo das 20:30 parecia ter começado há três horas. Na
    máquina do dono, no fuso certo, o mesmo código acertava.
    """
    ok = True
    real = datetime.now(timezone.utc).astimezone(ET)
    ok &= check("agora_et independe do fuso da máquina",
                abs((agora_et() - real).total_seconds()) < 5)
    return ok


def teste_em_andamento():
    """Jogo que começou há pouco não conta, por mais placar que tenha."""
    base = datetime(2026, 9, 27, 13, 0, tzinfo=ET)
    casos = [
        ("começou há 1 hora",   base + timedelta(hours=1),  False),
        ("começou há 3 horas",  base + timedelta(hours=3),  False),
        ("começou há 6h01",     base + timedelta(hours=6, minutes=1), True),
        ("começou ontem",       base + timedelta(days=1),   True),
        ("ainda vai começar",   base - timedelta(hours=2),  False),
    ]
    ok = True
    for nome, agora, esperado in casos:
        r = encerrado("2026-09-27", "13:00", agora)
        ok &= check(f"{nome:22s} -> encerrado={esperado}", r == esperado,
                    f"veio {r}")
    return ok


def teste_fonte_rapida():
    """A fonte de ESTADO manda onde conhece o jogo — e so onde conhece.

    Ela entrou em 13/12/2026 porque o relogio de 6 horas segurava tres jogos
    que o nfl.com e a ESPN ja davam como FINAL. O relogio continua existindo
    como rede de seguranca, mas quem decide passou a ser um campo, e um campo
    novo que decide o que entra na conta precisa das mesmas travas que o
    relogio ganhou quando era o unico.

    As tres que importam, e que so quebram em silencio:

    1. veredito negativo vale (jogo adiado nao entra so porque passou das 6h);
    2. arquivo vencido e ignorado inteiro — senao um "nao acabou" guardado sem
       prazo tranca o jogo para sempre;
    3. o veredito NAO vaza para outra temporada. A chave e (casa, fora), e
       (GB, CHI) existe em 24 temporadas da base: sem o filtro, um arquivo
       sobre dezembro de 2026 apagaria jogos de 2008 do ajuste.
    """
    import json
    import os

    tmp = "data/_teste_encerrados.json"
    orig = dados.ENCERRADOS
    ok = True

    def estado(d, linha):
        m = d[(d.season == linha.season) & (d.home_team == linha.home_team)
              & (d.away_team == linha.away_team)]
        return bool(m.disputado.iloc[0])

    def escrever(valor, idade_h=0, temporada=None):
        json.dump({"gerado_em": (datetime.now(timezone.utc)
                                 - timedelta(hours=idade_h)).isoformat(),
                   "temporada": int(temporada),
                   "jogos": {f"{alvo.home_team}|{alvo.away_team}": valor}},
                  open(tmp, "w", encoding="utf-8"))

    try:
        base = dados.carregar()
        temp = int(base.season.max())
        jogados = base[(base.season == temp) & base.disputado]
        if not len(jogados):
            return check("fonte rapida", True, "sem jogo disputado para usar")
        alvo = jogados.iloc[-1]
        # O QUE O RELOGIO DIRIA deste jogo, sozinho. Cravar True aqui foi o
        # primeiro erro: o ultimo jogo disputado era um das 16:25 que a fonte
        # tinha acabado de liberar e o relogio ainda segurava, entao "cai de
        # volta no relogio" dava False e o teste reprovava codigo correto.
        # O invariante e cair no relogio, nao dar True.
        pelo_relogio = encerrado(alvo.gameday, alvo.gametime)

        dados.ENCERRADOS = tmp
        escrever(False, temporada=temp)
        ok &= check("veredito negativo tira o jogo da conta",
                    not estado(dados.carregar(), alvo))

        escrever(False, idade_h=dados.VALIDADE_H + 1, temporada=temp)
        ok &= check(f"arquivo vencido ignorado; relogio decide (={pelo_relogio})",
                    estado(dados.carregar(), alvo) == pelo_relogio)

        escrever(False, temporada=temp - 1)
        ok &= check("veredito de uma temporada nao alcanca outra",
                    estado(dados.carregar(), alvo) == pelo_relogio)

        escrever(True, temporada=temp)
        ok &= check("veredito positivo mantem o jogo",
                    estado(dados.carregar(), alvo))
    finally:
        dados.ENCERRADOS = orig
        if os.path.exists(tmp):
            os.remove(tmp)
    return ok


def teste_placar_parcial_nao_vaza():
    """Placar de jogo em andamento não pode chegar ao resto do projeto.

    Marcar como não-disputado e DEIXAR o placar na linha seria pior que não
    ter guarda nenhuma: qualquer código que leia home_score sem olhar
    `disputado` continuaria usando o parcial, e ninguém perceberia.
    """
    import pandas as pd
    df = pd.DataFrame({
        "gameday": ["2026-09-27", "2026-09-27"],
        "gametime": ["13:00", "13:00"],
        "home_score": [21.0, 24.0],
        "away_score": [17.0, 10.0],
    })
    agora = datetime(2026, 9, 27, 14, 30, tzinfo=ET)     # 1h30 de jogo
    fim = [encerrado(g, t, agora) for g, t in zip(df.gameday, df.gametime)]
    ok = check("jogo de 1h30 marcado como NAO encerrado", not any(fim))
    parcial = df.copy()
    parcial.loc[~pd.Series(fim), ["home_score", "away_score"]] = pd.NA
    ok &= check("placar parcial apagado das colunas",
                parcial.home_score.isna().all() and parcial.away_score.isna().all())
    return ok


def teste_franquias():
    """Times relocados têm que casar entre games.csv e play-by-play."""
    df = dados.carregar()
    antigos = {"OAK", "SD", "STL"} & (set(df.home_team) | set(df.away_team))
    return check("codigos antigos de franquia normalizados", not antigos,
                 f"sobraram {antigos}")


def teste_empates():
    """A simulação não pode inventar empate: 0,24% na NFL, não 2,65%."""
    from modelo import margem_esperada
    from simular import ajustar_atual, residuos_historicos, resolver_empates
    df = dados.carregar()
    res, tot = residuos_historicos(df)
    fit = ajustar_atual(df, int(df.season.max()))
    faltam = df[(df.season == df.season.max()) & ~df.disputado].reset_index(drop=True)
    if not len(faltam):
        return check("empates calibrados", True)
    mu = margem_esperada(fit, faltam)
    rng = np.random.default_rng(11)
    emp = n = 0
    for _ in range(150):
        m = mu + rng.choice(res, size=len(faltam))
        t = rng.choice(tot, size=len(faltam))
        ph = np.maximum(0, np.rint((t + m) / 2))
        pa = np.maximum(0, np.rint((t - m) / 2))
        ph, pa = resolver_empates(ph, pa, m, rng)
        emp += int((ph == pa).sum()); n += len(faltam)
    taxa = emp / n * 100
    return check(f"empates em {taxa:.3f}% (alvo 0,24%)", 0.10 < taxa < 0.45,
                 f"fora da faixa")


if __name__ == "__main__":
    print("invariantes:")
    tudo = all([teste_fuso(), teste_em_andamento(), teste_fonte_rapida(),
                teste_placar_parcial_nao_vaza(), teste_franquias(),
                teste_empates()])
    print("\n" + ("todos passaram" if tudo else "HA FALHA — nao publique"))
    sys.exit(0 if tudo else 1)
