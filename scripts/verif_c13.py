#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vérification indépendante C13 : recalcule V3/V4 directement depuis les CSV bruts
(sans passer par analyse_c13.py) et rejoue le verdict.

  python3 scripts/verif_c13.py
"""
import csv
import json
import math
import os

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lire_hist(dir_run):
    lignes = {}
    with open(os.path.join(RACINE, "results", dir_run, "historique.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lignes[int(r["step"])] = (float(r["perte_train"]), float(r["perte_val"]),
                                      float(r["perte_val_entiere"]))
    return lignes


def main():
    droit = lire_hist("c13_smax_s901")
    rep = lire_hist("c13_smax_reprise_s901")
    const = lire_hist("c13_const_s901")
    # V3 — écarts sur les points communs, tolérance ±1e-10
    ec_max = 0.0
    for p in sorted(set(droit) & set(rep)):
        for i in range(3):
            ec_max = max(ec_max, abs(droit[p][i] - rep[p][i]))
    print(f"V3 recalculé : {len(set(droit) & set(rep))} points communs, "
          f"écart max {ec_max:.3e} → {'IDENTIQUE ✔' if ec_max <= 1e-10 else 'ÉCHEC'}")
    # V4 — finitude partout, décroissance de la val sur les deux variantes
    tout = [droit, rep, const]
    fini = all(math.isfinite(v) for h in tout for r in h.values() for v in r)
    ps = sorted(droit)
    d1 = droit[ps[-1]][1] < droit[ps[0]][1]
    pc = sorted(const)
    d2 = const[pc[-1]][1] < const[pc[0]][1]
    print(f"V4 recalculé : pertes toutes finies {'✔' if fini else 'NON'} ; "
          f"val décroît smax {'✔' if d1 else 'NON'}, dlind-const {'✔' if d2 else 'NON'}")
    # cohérence avec l'analyse officielle
    chemin = os.path.join(RACINE, "results", "c13_analyse.json")
    if os.path.exists(chemin):
        an = json.load(open(chemin, encoding="utf-8"))
        ecart = abs(an["V3_ecarts"]["train"] + an["V3_ecarts"]["val"]
                    + an["V3_ecarts"]["entiere"] - ec_max) if ec_max else 0.0
        print(f"cohérence analyse↔vérification : verdicts "
              f"{'CONCORDANTS ✔' if an['V3_ok'] == (ec_max <= 1e-10) and an['V4_ok'] == (fini and d1 and d2) else 'DIVERGENTS'}")


if __name__ == "__main__":
    main()
