"""Controle da leitura condicional: condicionar a amostra == forcar o jogo?

A secao de swings nao simula duas vezes por jogo. Ela le, da MESMA amostra de
temporadas, a fatia em que o time venceu aquele jogo e a fatia em que perdeu.

O argumento de que isso e exato e curto — o erro de cada jogo e sorteado
independentemente, entao condicionar num jogo nao mexe nos outros — e
argumento curto e exatamente o tipo de coisa que passa despercebida quando
esta errada. Entao aqui o argumento nao vale: vale a medicao.

O caminho de controle (`forcar=`) re-sorteia o jogo ate o lado pedido vencer, e
roda a temporada inteira de novo. E caro e serve so para isto.

    python conferir_condicional.py
"""
import sys

import numpy as np

from dados import carregar
from simular import simular

N_COND = 20000     # amostra de onde sai a leitura condicional
N_FORC = 8000      # cada ramo forcado, sorteado do zero
ALVOS = 4          # jogos conferidos, dos mais equilibrados


def main():
    df = carregar()
    temporada = int(df.season.max())
    print(f"amostra condicional: {N_COND} temporadas de {temporada}")
    _, sw, meta = simular(df, temporada, N_COND, seed=7)
    if not len(sw):
        sys.exit("nenhum par time-jogo passou do tamanho minimo de ramo")

    # ESCOLHA DOS ALVOS: onde o controle PODE reprovar.
    #
    # A primeira versao pegava os jogos mais equilibrados, e dois dos quatro
    # alvos saiam com 0,00% contra 0,00% e 99,9% contra 99,9% — times ja
    # eliminados ou ja classificados, onde os dois caminhos concordam porque
    # nao ha nada sobre o que discordar. Um controle assim passa de qualquer
    # jeito, inclusive se a leitura condicional estivesse errada.
    #
    # O alvo util e onde a probabilidade esta LONGE das bordas e o swing e
    # grande: ali um vies de leitura apareceria. Os dois ramos ainda precisam
    # ser grandes, senao o ruido engole a diferenca que se quer medir.
    eq = sw[(sw.mandante == 1)
            & sw.playoffs_v.between(10, 90)
            & sw.playoffs_d.between(5, 95)
            & (sw[["n_vitoria", "n_derrota"]].min(axis=1) >= N_COND * 0.2)].copy()
    if len(eq) < ALVOS:
        sys.exit(f"so {len(eq)} pares discriminam; controle sem poder")
    alvos = eq.reindex(eq.playoffs_swing.abs().sort_values(
        ascending=False).index).head(ALVOS)

    print(f"\n{'jogo':<14} {'lado':<5} {'condicional':>12} {'forcado':>10} "
          f"{'dif':>7} {'ep dif':>7}")
    print("-" * 60)
    pior, piorz = 0.0, 0.0
    for _, r in alvos.iterrows():
        g = int(r.jogo)
        for lado, campo in (("H", "casa"), ("A", "fora")):
            _, _, _ = None, None, None
            t_f, _sw_f, _m = simular(df, temporada, N_FORC, seed=101,
                                     forcar={g: lado})
            time = r.time if lado == "H" else r.adversario
            pf = float(t_f.loc[t_f.time == time, "playoffs_%"].iloc[0])
            pc = float(r.playoffs_v if lado == "H" else
                       sw[(sw.jogo == g) & (sw.time == r.adversario)].playoffs_v.iloc[0])
            nc = int(r.n_vitoria if lado == "H" else
                     sw[(sw.jogo == g) & (sw.time == r.adversario)].n_vitoria.iloc[0])
            ep = float(np.sqrt(pc * (100 - pc) / nc + pf * (100 - pf) / N_FORC))
            dif = pf - pc
            z = dif / ep if ep else 0.0
            print(f"{r.time}x{r.adversario:<10} {campo:<5} {pc:11.2f}% {pf:9.2f}% "
                  f"{dif:+7.2f} {ep:7.2f}   z={z:+.2f}")
            pior = max(pior, abs(dif)); piorz = max(piorz, abs(z))

    print("-" * 60)
    print(f"maior diferenca: {pior:.2f} pp   maior z: {piorz:.2f}")
    # z acima de 3 em 8 comparacoes e sinal de vies, nao de sorteio.
    if piorz > 3.0:
        sys.exit("\nREPROVOU: condicionar e forcar dao respostas diferentes.")
    print("\npassou: os dois caminhos concordam dentro do ruido de amostragem.")


if __name__ == "__main__":
    main()
