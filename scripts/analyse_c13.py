#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyse officielle C13 (PROTOCOLE_C13.md §3) : verdicts V1-V4 depuis les runs bruts.

  python3 scripts/analyse_c13.py
"""
import json
import math
import os
import sys

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"smax": "c13_smax_s901", "dlind-const": "c13_const_s901", "reprise": "c13_smax_reprise_s901"}
D = os.path.join(RACINE, "results")


def charger(nom):
    d = os.path.join(D, RUNS[nom])
    res = json.load(open(os.path.join(d, "resume.json"), encoding="utf-8"))
    hist = []
    with open(os.path.join(d, "historique.csv"), encoding="utf-8") as f:
        for l in f.read().strip().split("\n")[1:]:
            p, pt, pv, pe, t = l.split(",")
            hist.append((int(p), float(pt), float(pv), float(pe), float(t)))
    temps = []
    with open(os.path.join(d, "temps_pas.csv"), encoding="utf-8") as f:
        for l in f.read().strip().split("\n")[1:]:
            p, t = l.split(",")
            temps.append((int(p), float(t)))
    return res, hist, temps


def vitesse_hors_evals(temps, pas_evals):
    """Secondes/pas médianes sur les pas qui ne sont PAS des pas d'éval."""
    deltas = []
    for (p1, t1), (p2, t2) in zip(temps, temps[1:]):
        if p2 not in pas_evals and (p2 - p1) == 1:
            deltas.append(t2 - t1)
    deltas.sort()
    return deltas[len(deltas) // 2] if deltas else float("nan")


def main():
    manquant = [n for n in RUNS if not os.path.exists(os.path.join(D, RUNS[n], "resume.json"))]
    if manquant:
        raise SystemExit(f"runs absents ou non terminés : {manquant}")
    donnees = {n: charger(n) for n in RUNS}
    evals = {p for p, *_ in donnees["smax"][1]}
    print("C13 (d=768, 4 couches, T=256, lot 8, 28,6 M boutons, fr1m, 30 pas, seed 901)")
    print()
    v1 = {}
    for v in ("smax", "dlind-const"):
        res, hist, temps = donnees[v]
        sp = vitesse_hors_evals(temps, evals)
        v1[v] = sp
        print(f"V1 {v:<12} : {sp:.2f} s/pas hors évals ({res['secondes_par_pas']:.2f} s/pas brut "
              f"évals tous les 5 pas) | RAM pic {res['ram_pic_mo']:.0f} Mo | "
              f"params {res['params']:,}")
        for budget in (18000, 60000):
            print(f"    extrapolation {budget:>6} pas : {sp * budget / 3600:.1f} h "
                  f"(propre) ; segment GitHub 5 h 30 ≈ {int(5.5 * 3600 / sp):,} pas")
    # V2 (RAM)
    v2 = {v: donnees[v][0]["ram_pic_mo"] for v in ("smax", "dlind-const")}
    ram_ok = all(r < 7000 for r in v2.values())
    print(f"V2 RAM pic : smax {v2['smax']:.0f} Mo, dlind-const {v2['dlind-const']:.0f} Mo "
          f"(plafond GitHub ~7000 Mo) → {'✔' if ram_ok else 'DÉPASSE — réduire avant C15'}")
    # V3 : reprise exacte
    _, hist_droit, _ = donnees["smax"]
    _, hist_rep, _ = donnees["reprise"]
    droit = {r[0]: r for r in hist_droit}
    rep = {r[0]: r for r in hist_rep}
    communs = sorted(set(droit) & set(rep))
    ec_train = max(abs(droit[p][1] - rep[p][1]) for p in communs) if communs else math.inf
    ec_val = max(abs(droit[p][2] - rep[p][2]) for p in communs) if communs else math.inf
    ec_ent = max(abs(droit[p][3] - rep[p][3]) for p in communs) if communs else math.inf
    v3_ok = communs and max(ec_train, ec_val, ec_ent) <= 1e-10
    print(f"V3 reprise (15+15 vs 30 droits, {len(communs)} points communs {communs}) : "
          f"écarts max train {ec_train:.2e}, val {ec_val:.2e}, entière {ec_ent:.2e} "
          f"→ {'IDENTIQUE ✔' if v3_ok else 'ÉCHEC — C15 BLOQUÉ'}")
    # V4 : NaN/inf + val décroît
    ok_nan = all(math.isfinite(r[1]) and math.isfinite(r[2]) and math.isfinite(r[3])
                 for n in RUNS for r in donnees[n][1])
    decroît = {v: donnees[v][1][-1][2] < donnees[v][1][0][2] for v in ("smax", "dlind-const")}
    v4_ok = ok_nan and all(decroît.values())
    print(f"V4 : aucune perte NaN/inf : {'✔' if ok_nan else 'ÉCHEC'} ; "
          f"val(30) < val(0) : {decroît} → {'✔' if v4_ok else 'ÉCHEC'}")
    sortie = {"V1_s_par_pas_hors_evals": v1, "V2_ram_pic_mo": v2, "V2_ok": ram_ok,
              "V3_ecarts": {"train": ec_train, "val": ec_val, "entiere": ec_ent},
              "V3_points": communs, "V3_ok": v3_ok, "V4_ok": v4_ok,
              "decroissance_val": decroît}
    with open(os.path.join(D, "c13_analyse.json"), "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=1, ensure_ascii=False)
    print("\nanalyse écrite : results/c13_analyse.json")


if __name__ == "__main__":
    main()
