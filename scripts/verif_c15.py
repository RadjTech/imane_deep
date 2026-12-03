#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vérification indépendante C15 : recalcule V2/V3/V4 depuis les fichiers bruts
(sans passer par analyse_c15.py) et compare les verdicts.

  python3 scripts/verif_c15.py
"""
import csv
import json
import math
import os
import random

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTES = ("dlind-elu1", "dlind-const", "smax")
SEEDS = (911, 922, 933)


def lire_test(v, s):
    with open(os.path.join(RACINE, "results", f"c15_{v}_s{s}", "test.json"), encoding="utf-8") as f:
        return json.load(f)["test_best"]


def lire_hist(v, s):
    with open(os.path.join(RACINE, "results", f"c15_{v}_s{s}", "historique.csv"), encoding="utf-8") as f:
        ps = [int(r["step"]) for r in csv.DictReader(f)]
    return ps


def ic_bootstrap(valeurs, n=10000, seed=0):
    rng = random.Random(seed)
    ms = []
    for _ in range(n):
        e = [valeurs[rng.randrange(len(valeurs))] for _ in valeurs]
        ms.append(sum(e) / len(e))
    ms.sort()
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main():
    test = {v: [lire_test(v, s) for s in SEEDS] for v in VARIANTES}
    # V3 — continuité des historiques (points d'éval croissants, 0 → 30000, multiples de 600)
    pb = []
    for v in VARIANTES:
        for s in SEEDS:
            ps = lire_hist(v, s)
            if ps != sorted(ps) or len(ps) != len(set(ps)) or ps[0] != 0 or ps[-1] != 30000 \
                    or any((b - a) % 600 for a, b in zip(ps, ps[1:])):
                pb.append(f"c15_{v}_s{s}")
    print(f"V3 recalculé (continuité 9 historiques) : {'INTÈGRES ✔' if not pb else pb}")
    # V2 — duel recalculé
    for a, b in (("dlind-const", "smax"), ("dlind-elu1", "smax")):
        diffs = [test[b][i] - test[a][i] for i in range(3)]
        m = sum(diffs) / 3
        lo, hi = ic_bootstrap(diffs)
        verdict = "descriptif (IC contient 0)" if lo <= 0 <= hi else (
            f"{a} devant" if m > 0 else f"{b} devant")
        print(f"V2 recalculé {b} − {a} : {m:+.4f} IC [{lo:+.4f} ; {hi:+.4f}] → {verdict}")
    # V4 recalculé
    c12 = json.load(open(os.path.join(RACINE, "results", "c12_ngram_fr100m.json"), encoding="utf-8"))
    compteur = c12.get("test", c12.get("val"))
    best = min(sum(test[v]) / 3 for v in VARIANTES)
    print(f"V4 recalculé : écart meilleur réseau ↔ compteur {best - compteur:+.4f} ; "
          f"hésitation réseau {math.exp(-best):.2f} vs compteur {math.exp(-compteur):.2f} lettres")
    # cohérence avec l'analyse officielle
    an = json.load(open(os.path.join(RACINE, "results", "c15_analyse.json"), encoding="utf-8"))
    ok = an["V3_garde_ok"] == (not pb)
    ecart = abs(an["V4"]["ecart_reseau_compteur"] - (best - compteur)) < 1e-9
    print(f"cohérence analyse↔vérification : {'CONCORDANTS ✔' if ok and ecart else 'DIVERGENTS'}")


if __name__ == "__main__":
    main()
