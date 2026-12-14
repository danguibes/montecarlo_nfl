"""Cores dos 32 times, da mesma fonte publica que ja diz o estado dos jogos.

Escrever 32 pares de hexadecimal a mao daria 64 chances de errar em silencio —
cor trocada nao quebra nada, so fica estranho, e ninguem confere. Aqui elas sao
BUSCADAS e gravadas em data/cores.json.

NAO entra em atualizar.py de proposito: cor de time muda a cada muitos anos, e
uma chamada de rede a mais por dia so acrescenta um jeito de a rotina falhar.
Rode a mao quando um time mudar de identidade visual.

    python cores.py
"""
import json
import sys

import requests

from placar import UA, sigla
from playoffs import TIMES

URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams?limit=50"
SAIDA = "data/cores.json"


def main():
    r = requests.get(URL, headers=UA, timeout=30)
    r.raise_for_status()
    times = r.json()["sports"][0]["leagues"][0]["teams"]

    cores = {}
    for t in times:
        t = t["team"]
        s = sigla(t["abbreviation"])
        if s not in TIMES:
            print(f"  sigla fora da lista, ignorada: {t['abbreviation']}")
            continue
        cores[s] = {"cor": "#" + t["color"], "alt": "#" + t.get("alternateColor", t["color"])}

    faltando = [t for t in TIMES if t not in cores]
    if faltando:
        sys.exit(f"sem cor para {faltando} — nao grava parcial")

    json.dump(cores, open(SAIDA, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(f"gravado {SAIDA} com {len(cores)} times")
    for s in sorted(cores)[:4]:
        print(f"  {s}: {cores[s]['cor']} / {cores[s]['alt']}")


if __name__ == "__main__":
    main()
