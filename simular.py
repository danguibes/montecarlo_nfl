"""Monte Carlo da temporada: simula os jogos que faltam e semeia os playoffs.

O placar de cada jogo vem em duas partes independentes:

  margem ~ empírica, centrada na margem esperada do modelo
  total  ~ empírica, centrada no total médio da liga

e o placar sai de (total ± margem)/2. Margem e total são praticamente
independentes em futebol americano, e separá-los é o que permite usar a
distribuição empírica da margem — com os picos em 3 e 7 que nenhuma família
paramétrica reproduz.

Os pontos importam pouco para a classificação (só entram a partir do 7º
critério de desempate), mas importam para nada ser inventado: o motor de
playoffs recebe placares, como receberia da vida real.

    python simular.py --n 10000
"""
import argparse
import json

import numpy as np
import pandas as pd

from dados import carregar
from modelo import ajustar, margem_esperada, prior_da_temporada
from playoffs import (CONF_DE, DIV_DE, DIVISOES, TIMES, Temporada,
                      n_wildcards, semear)

LAM, ENC = 8.0, 0.7

# EMPATES. Arredondar (total ± margem)/2 produz placar igual sempre que a
# margem contínua cai perto de zero — e isso dava 2,65% de empates na
# simulação, contra 0,24% na NFL de verdade. Onze vezes demais.
#
# Empate na NFL exige a prorrogação inteira terminar nivelada, o que quase
# nunca acontece; o normal é alguém marcar um field goal. Então o empate de
# arredondamento é resolvido como a prorrogação resolve — três pontos para o
# lado que a margem contínua favorecia —, e só uma fração deles sobrevive,
# calibrada para reproduzir a taxa real.
EMPATE_REAL = 0.0024
EMPATE_BRUTO = 0.0265
MANTER_EMPATE = EMPATE_REAL / EMPATE_BRUTO


def resolver_empates(ph, pa, margem, rng):
    emp = ph == pa
    if not emp.any():
        return ph, pa
    manter = rng.random(len(ph)) < MANTER_EMPATE
    ajusta = emp & ~manter
    if not ajusta.any():
        return ph, pa
    lado = np.sign(margem)
    zero = ajusta & (lado == 0)
    if zero.any():
        lado = lado.copy()
        lado[zero] = np.where(rng.random(int(zero.sum())) < 0.5, 1.0, -1.0)
    ph = np.where(ajusta & (lado > 0), ph + 3, ph)
    pa = np.where(ajusta & (lado < 0), pa + 3, pa)
    return ph, pa


def residuos_historicos(df, lam=LAM, enc=ENC):
    """Erros do modelo em temporadas passadas — a fonte do sorteio.

    Usar a distribuição empírica em vez de uma Normal preserva os picos de
    margem em 3 e 7. A Normal erra exatamente onde o futebol americano é mais
    concentrado.
    """
    times = sorted(set(df.home_team) | set(df.away_team))
    res, tot = [], []
    for temporada in sorted(df.season.unique()):
        ant = df[(df.season == temporada - 1) & df.disputado]
        if not len(ant):
            continue
        prior = prior_da_temporada(ant, times, enc, lam)
        atual = df[df.season == temporada]
        for semana in sorted(atual.week.unique()):
            passado = atual[(atual.week < semana) & atual.disputado]
            alvo = atual[(atual.week == semana) & atual.disputado]
            if not len(alvo):
                continue
            fit = ajustar(passado, times, prior=prior, lam=lam)
            res.append(alvo.margem.to_numpy(float) - margem_esperada(fit, alvo))
            tot.append(alvo.total_pts.to_numpy(float))
    return np.concatenate(res), np.concatenate(tot)


def ajustar_atual(df, temporada, lam=LAM, enc=ENC):
    times = sorted(set(df.home_team) | set(df.away_team))
    ant = df[(df.season == temporada - 1) & df.disputado]
    prior = prior_da_temporada(ant, times, enc, lam) if len(ant) else None
    passado = df[(df.season == temporada) & df.disputado]
    return ajustar(passado, times, prior=prior, lam=lam)


# Abaixo deste tamanho de ramo o swing vira ruido de amostragem e nao e
# publicado. Com 20 mil temporadas, um jogo de 95/5 deixa 1.000 temporadas no
# ramo raro — erro padrao de ~1,5 ponto percentual na diferenca, que ja e da
# ordem de alguns swings de verdade.
MIN_RAMO = 500


def impor(forcar, ph, pa, mu, hist_res, hist_tot, rng):
    """Re-sorteia um jogo ate o lado pedido vencer — o caminho de CONTROLE.

    Existe para conferir a leitura condicional, nao para a pagina: condicionar
    a amostra ja da a mesma resposta de graca, e por isso a pagina usa aquela.
    Se os dois caminhos discordarem, e a leitura condicional que esta errada.
    """
    for g, lado in forcar.items():
        for _ in range(60):
            if (ph[g] > pa[g]) if lado == "H" else (ph[g] < pa[g]):
                break
            m = mu[g] + rng.choice(hist_res)
            tt = rng.choice(hist_tot)
            ph[g] = max(0, int(round((tt + m) / 2)))
            pa[g] = max(0, int(round((tt - m) / 2)))
        else:                                   # desfecho raro: impoe
            meio = int(round(float(rng.choice(hist_tot)) / 2))
            ph[g], pa[g] = (meio + 2, meio - 1) if lado == "H" else (meio - 1, meio + 2)
    return ph, pa


def condicionais(faltam, quem_venceu, marca, idx, marcas):
    """Quanto cada jogo que falta move cada time, medido na mesma amostra.

    Para cada jogo e cada um dos dois times, a probabilidade de playoffs,
    divisao e cabeca 1 em duas fatias da amostra: as temporadas em que aquele
    time venceu aquele jogo, e as em que perdeu. O swing e a diferenca.

    Empate sai das duas fatias. Sao 0,24% das temporadas e nao e "ganhar" nem
    "perder" — jogar os empates em qualquer um dos lados enviesaria o lado
    menor justamente nos jogos equilibrados, que sao os que interessam.

    O ERRO PADRAO VAI JUNTO, e nao e enfeite. O ramo raro de um jogo
    desequilibrado tem poucas temporadas, e um swing de 2 pontos ali pode ser
    so o sorteio. Sem essa coluna, ordenar por swing poe o ruido no topo.
    """
    linhas = []
    for g in range(len(faltam)):
        casa = faltam.home_team.iloc[g]
        fora = faltam.away_team.iloc[g]
        venceu_casa = quem_venceu[g] == 1
        venceu_fora = quem_venceu[g] == 0
        for time, ganhou, perdeu, mandante in ((casa, venceu_casa, venceu_fora, True),
                                               (fora, venceu_fora, venceu_casa, False)):
            nv, nd = int(ganhou.sum()), int(perdeu.sum())
            if min(nv, nd) < MIN_RAMO:
                continue
            i = idx[time]
            linha = {"jogo": g, "time": time,
                     "adversario": fora if mandante else casa,
                     "mandante": int(mandante),
                     "semana": int(faltam.week.iloc[g]),
                     "data": str(faltam.gameday.iloc[g])[:10],
                     "p_vitoria": nv / (nv + nd) * 100,
                     "n_vitoria": nv, "n_derrota": nd}
            for m in marcas:
                pv = float(marca[m][i][ganhou].mean()) * 100
                pp = float(marca[m][i][perdeu].mean()) * 100
                linha[f"{m}_v"] = pv
                linha[f"{m}_d"] = pp
                linha[f"{m}_swing"] = pv - pp
                linha[f"{m}_se"] = float(np.sqrt(pv * (100 - pv) / nv
                                                 + pp * (100 - pp) / nd))
            linhas.append(linha)
    return pd.DataFrame(linhas)


def simular(df, temporada, n=10000, seed=7, forcar=None):
    rng = np.random.default_rng(seed)
    hist_res, hist_tot = residuos_historicos(df)
    fit = ajustar_atual(df, temporada)

    atual = df[df.season == temporada]
    jogados = atual[atual.disputado]
    faltam = atual[~atual.disputado].reset_index(drop=True)
    mu = margem_esperada(fit, faltam)
    wc = n_wildcards(temporada)

    # base: o que já aconteceu
    base_casa = jogados.home_team.to_numpy()
    base_fora = jogados.away_team.to_numpy()
    base_ph = jogados.home_score.to_numpy(float)
    base_pa = jogados.away_score.to_numpy(float)
    f_casa = faltam.home_team.to_numpy()
    f_fora = faltam.away_team.to_numpy()

    # Vitorias REAIS ate agora. Ler isto do T da ultima simulacao — que foi o
    # primeiro erro aqui — mostra o registro de uma temporada inventada como se
    # fosse o de hoje, e ninguem estranha porque o numero parece plausivel.
    real = Temporada(base_casa, base_fora, base_ph, base_pa)
    v_hoje = {t: (real.v[t], real.d[t], real.e[t]) for t in TIMES}

    idx = {t: i for i, t in enumerate(TIMES)}
    cont_seed = np.zeros((len(TIMES), 8), int)     # 0 = fora; 1..7 = cabeça
    vitorias = np.zeros((len(TIMES), n), np.int16)

    # CONDICIONAIS. Guardar, por temporada simulada, quem venceu cada jogo que
    # falta e quem se classificou, permite ler a pergunta "e se o time ganhar
    # este jogo?" da MESMA amostra, sem simular de novo.
    #
    # Isso e exato, nao aproximado: o erro de cada jogo e sorteado
    # independentemente do erro dos outros, entao condicionar no resultado de um
    # jogo nao mexe na distribuicao dos demais. Equivale a fixar o resultado.
    # Ha um controle que mede isso em vez de confiar no argumento — ver
    # conferir_condicional().
    quem_venceu = np.zeros((len(faltam), n), np.int8)   # 1 casa, 0 fora, 2 empate
    MARCAS = ("playoffs", "divisao", "cabeca1")
    marca = {m: np.zeros((len(TIMES), n), bool) for m in MARCAS}

    for s in range(n):
        margem = mu + rng.choice(hist_res, size=len(faltam))
        total = rng.choice(hist_tot, size=len(faltam))
        ph = np.rint((total + margem) / 2).astype(int)
        pa = np.rint((total - margem) / 2).astype(int)
        ph = np.maximum(ph, 0)
        pa = np.maximum(pa, 0)
        ph, pa = resolver_empates(ph, pa, margem, rng)
        if forcar:
            ph, pa = impor(forcar, ph, pa, mu, hist_res, hist_tot, rng)

        T = Temporada(np.concatenate([base_casa, f_casa]),
                      np.concatenate([base_fora, f_fora]),
                      np.concatenate([base_ph, ph]),
                      np.concatenate([base_pa, pa]))
        for t in TIMES:
            vitorias[idx[t], s] = T.v[t]
        quem_venceu[:, s] = np.where(ph > pa, 1, np.where(ph < pa, 0, 2))
        sorteio = {t: rng.random() for t in TIMES}
        for conf in ("AFC", "NFC"):
            for pos, t in enumerate(semear(T, conf, sorteio, wc), 1):
                cont_seed[idx[t], pos] += 1
                i = idx[t]
                marca["playoffs"][i, s] = True
                if pos <= 4:
                    marca["divisao"][i, s] = True
                if pos == 1:
                    marca["cabeca1"][i, s] = True
        if (s + 1) % 500 == 0:
            print(f"  {s+1}/{n}", end="\r", flush=True)
    print(" " * 30, end="\r")

    linhas = []
    for t in TIMES:
        i = idx[t]
        c = cont_seed[i]
        v = vitorias[i]
        linhas.append({
            "time": t, "conf": CONF_DE[t], "divisao": DIV_DE[t],
            "v": v_hoje[t][0], "d": v_hoje[t][1], "e": v_hoje[t][2],
            "vitorias_medias": float(v.mean()),
            "v_p10": float(np.percentile(v, 10)), "v_p90": float(np.percentile(v, 90)),
            "playoffs_%": c[1:].sum() / n * 100,
            "divisao_%": c[1:5].sum() / n * 100,
            "cabeca1_%": c[1] / n * 100,
            **{f"seed{p}_%": c[p] / n * 100 for p in range(1, 8)},
        })
    swings = condicionais(faltam, quem_venceu, marca, idx, MARCAS)
    return pd.DataFrame(linhas), swings, {"n": n, "faltam": len(faltam),
                                  "jogados": len(jogados),
                                  "casa": fit["casa"], "descanso": fit["descanso"],
                                  "rating": fit["rating"].to_dict()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--temporada", type=int, default=None)
    args = ap.parse_args()

    df = carregar()
    temporada = args.temporada or int(df.season.max())
    print(f"simulando {args.n} temporadas de {temporada}…")
    t, swings, meta = simular(df, temporada, args.n)
    t = t.sort_values(["conf", "playoffs_%"], ascending=[True, False])
    print(f"\n{meta['jogados']} jogos disputados, {meta['faltam']} restantes")
    print(f"vantagem de casa ajustada: {meta['casa']:+.2f} pontos\n")
    for conf in ("AFC", "NFC"):
        print(f"=== {conf} ===")
        c = t[t.conf == conf]
        print(c[["time", "divisao", "v", "d", "vitorias_medias",
                 "playoffs_%", "divisao_%", "cabeca1_%"]]
              .round(1).to_string(index=False))
        print()
    t.to_csv("out/simulacao.csv", index=False)
    swings.to_csv("out/condicionais.csv", index=False)
    json.dump(meta, open("out/simulacao_meta.json", "w"), indent=1)
    print("gravado out/simulacao.csv")

    if len(swings):
        top = swings.reindex(swings.playoffs_swing.abs().sort_values(
            ascending=False).index).head(12)
        print(f"\nmaiores swings de playoffs ({len(swings)} pares time-jogo):")
        for _, r in top.iterrows():
            onde = "x" if r.mandante else "@"
            print(f"  {r.time:>3} {onde} {r.adversario:<3} sem {r.semana:>2}  "
                  f"{r.playoffs_d:5.1f}% -> {r.playoffs_v:5.1f}%   "
                  f"swing {r.playoffs_swing:+5.1f} pp  (+-{r.playoffs_se:.1f})")
    print("gravado out/condicionais.csv")
