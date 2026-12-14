"""Estado dos jogos pelo placar publico da ESPN — a fonte RAPIDA.

O nflverse e a fonte de registro: agenda, descanso, spread, QB, historico desde
1999. Mas ele e um repositorio que se atualiza em lote, e num domingo de tarde
a diferenca entre "o jogo acabou" e "o arquivo foi atualizado" e de horas.

Esta fonte responde uma unica pergunta, e e a pergunta que o relogio de
dados.py so conseguia chutar: ESTE JOGO ACABOU? A ESPN publica um campo de
estado — `completed`, mais `state` em pre/in/post — em vez de deixar quem le
inferir pelo placar.

A DIFERENCA ENTRE ESTADO E PLACAR NAO E DETALHE.

O projeto irmao do Brasileirao perdeu um dia com isso: la as duas fontes
publicavam placar PARCIAL no intervalo, e concordavam entre si, entao a
conferencia cruzada — que era a defesa inteira — passava com nota maxima
enquanto o placar de um jogo pela metade entrava na tabela. Duas fontes
concordando num NUMERO nao dizem nada sobre o jogo ter acabado.

E esta fonte traz a armadilha na forma mais crua possivel: jogo que nem comecou
vem com placar `0`, nao vazio. Medido em 13/12/2026, com BUF @ GB ainda por
comecar:

    BUF   0 @   0 GB    completed=False  STATUS_SCHEDULED

Quem ler so o placar registra um 0 a 0 que nunca aconteceu. O campo de estado
nao e conforto: e a peca que segura isso.

SIGLAS. Medido contra os 32 do nflverse em 13/12/2026: 30 batem, duas nao.
Escrever o `de_para` sem medir deixaria Rams e Washington fora em silencio — o
sintoma seria um jogo que nunca confirma, que e o sintoma de nada.

    python placar.py            # semana corrente
    python placar.py --semana 13
"""
import argparse
import sys

import requests

from playoffs import TIMES

URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
UA = {"User-Agent": "montecarlo-nfl (uso pessoal)"}
DE_PARA = {"LAR": "LA", "WSH": "WAS"}
TIPO_REGULAR = 2


def sigla(a):
    return DE_PARA.get(a, a)


def buscar(semana=None, temporada=None, timeout=20):
    """{(casa, fora): {...}} para a semana pedida. Vazio se a fonte falhar.

    Falhar aqui NAO pode derrubar a atualizacao: esta fonte so acelera. Sem
    ela, dados.py volta a decidir pelo relogio, que e o que fazia antes.
    """
    p = {}
    if semana:
        p = {"seasontype": TIPO_REGULAR, "week": int(semana)}
        if temporada:
            p["dates"] = int(temporada)
    try:
        r = requests.get(URL, headers=UA, params=p, timeout=timeout)
        r.raise_for_status()
        eventos = r.json().get("events", [])
    except Exception as e:                      # rede, json, formato
        print(f"[placar] fonte rapida indisponivel ({type(e).__name__}); "
              f"seguindo so com o relogio", file=sys.stderr)
        return {}

    out = {}
    for e in eventos:
        c = e["competitions"][0]
        st = c["status"]["type"]
        lados = {x["homeAway"]: x for x in c["competitors"]}
        if "home" not in lados or "away" not in lados:
            continue
        casa = sigla(lados["home"]["team"]["abbreviation"])
        fora = sigla(lados["away"]["team"]["abbreviation"])
        if casa not in TIMES or fora not in TIMES:
            # Sigla nova (time renomeado, jogo de pro bowl). Pular em silencio
            # seria perder o jogo; abortar seria derrubar a atualizacao inteira
            # por causa de um. Avisa e segue — o relogio cobre esse jogo.
            print(f"[placar] sigla fora da lista: {fora} @ {casa}", file=sys.stderr)
            continue
        final = bool(st.get("completed"))
        out[(casa, fora)] = {
            "final": final,
            "estado": st.get("name", "?"),
            # Placar so sai quando o jogo acabou. Antes disso a ESPN manda 0,
            # e 0 aqui seria um resultado inventado.
            "ph": int(lados["home"].get("score") or 0) if final else None,
            "pa": int(lados["away"].get("score") or 0) if final else None,
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semana", type=int, default=None)
    ap.add_argument("--temporada", type=int, default=None)
    a = ap.parse_args()
    d = buscar(a.semana, a.temporada)
    print(f"{len(d)} jogos")
    for (casa, fora), v in d.items():
        placar = f"{v['pa']:>3} @ {v['ph']:>3}" if v["final"] else "  -     -"
        print(f"  {fora:>3} {placar} {casa:<3}  {v['estado']}")
    print(f"\nencerrados: {sum(v['final'] for v in d.values())}")
