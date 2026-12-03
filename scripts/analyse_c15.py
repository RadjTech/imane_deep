#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyse officielle C15 (PROTOCOLE_C15.md §3) : verdicts V1-V4.

  python3 scripts/analyse_c15.py
"""
import json
import math
import os
import random
import sys

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "scripts"))
VARIANTES = ("dlind-elu1", "dlind-const", "smax")
SEEDS = (911, 922, 933)
D = os.path.join(RACINE, "results")


def charger(chemin):
    return json.load(open(chemin, encoding="utf-8"))


def historique(dossier):
    h = []
    with open(os.path.join(D, dossier, "historique.csv"), encoding="utf-8") as f:
        for l in f.read().strip().split("\n")[1:]:
            p, pt, pv, pe, t = l.split(",")
            h.append((int(p), float(pt), float(pv), float(pe), float(t)))
    return h


def ic_bootstrap(valeurs, n=10000, seed=0):
    """IC percentile de la moyenne, rééchantillonnage sur les seeds."""
    rng = random.Random(seed)
    moyennes = []
    for _ in range(n):
        e = [valeurs[rng.randrange(len(valeurs))] for _ in valeurs]
        moyennes.append(sum(e) / len(e))
    moyennes.sort()
    return moyennes[int(0.025 * n)], moyennes[int(0.975 * n)]


def main():
    manquant = []
    for v in VARIANTES:
        for s in SEEDS:
            d = os.path.join(D, f"c15_{v}_s{s}")
            for f in ("ENV.json", "resume.json", "test.json", "historique.csv"):
                if not os.path.exists(os.path.join(d, f)):
                    manquant.append(f"c15_{v}_s{s}/{f}")
    if manquant:
        raise SystemExit(f"fichiers manquants (vague finale pas faite ?) : {manquant}")

    resume = {f"{v}_s{s}": charger(os.path.join(D, f"c15_{v}_s{s}", "resume.json"))
              for v in VARIANTES for s in SEEDS}
    test = {f"{v}_s{s}": charger(os.path.join(D, f"c15_{v}_s{s}", "test.json"))
            for v in VARIANTES for s in SEEDS}

    # V3 (garde) — intégrité AVANT tout verdict
    pb = []
    for k, r in resume.items():
        env = charger(os.path.join(D, f"c15_{k.split('_')[0]}_{k.split('_')[1]}_{k.split('_')[2]}", "ENV.json"))
        if env.get("cycle") != "c15" or env.get("code_modifie"):
            pb.append(f"{k} ENV")
        if r["budget"] != 30000 or r["d_model"] != 768 or r["lot"] != 8:
            pb.append(f"{k} réglages")
    pas_communs = []
    for v in VARIANTES:
        for s in SEEDS:
            h = historique(f"c15_{v}_s{s}")
            ps = [x[0] for x in h]
            if ps != sorted(ps) or len(ps) != len(set(ps)):
                pb.append(f"c15_{v}_s{s} historique non croissant")
            if ps and (ps[0] != 0 or ps[-1] != 30000 or any((b - a) % 600 for a, b in zip(ps, ps[1:]))):
                pb.append(f"c15_{v}_s{s} points d'éval incohérents")
            pas_communs.append(ps[-1])
    v3_ok = not pb

    # V1 (descriptif) — test_best par variante ; compteur de C12
    c12 = charger(os.path.join(D, "c12_ngram_fr100m.json"))
    print("C15 (fr100m, 30 000 pas, d=768 × 4 couches, lot 8, seeds 911/922/933) — test_best")
    v1 = {}
    for v in VARIANTES:
        vals = [test[f"{v}_s{s}"]["test_best"] for s in SEEDS]
        moy = sum(vals) / 3
        oe = [test[f"{v}_s{s}"]["oeuvres_best"] for s in SEEDS]
        v1[v] = {"test_best": vals, "moyenne": moy, "oeuvres_best": oe,
                 "pas_best": [resume[f"{v}_s{s}"]["pas_best"] for s in SEEDS]}
        print(f"  {v:<12} : {' '.join(f'{x:.4f}' for x in vals)} | moy {moy:.4f} | "
              f"œuvres {sum(oe)/3:.4f} | pas_best {v1[v]['pas_best']}")
    compteur = c12.get("test", c12.get("val"))
    print(f"  compteur (C12-V3) : {compteur:.4f} — écart meilleur réseau : "
          f"{min(v1[v]['moyenne'] for v in VARIANTES) - compteur:+.4f}")

    # V2 — le duel à l'échelle (test_best, IC bootstrap sur les 3 seeds)
    v2 = {}
    for a, b in (("dlind-const", "smax"), ("dlind-elu1", "smax")):
        diffs = [test[f"{b}_s{s}"]["test_best"] - test[f"{a}_s{s}"]["test_best"] for s in SEEDS]
        # diff = b − a ; positif ⇒ a devant
        m = sum(diffs) / 3
        lo, hi = ic_bootstrap(diffs)
        verdict = "descriptif (IC contient 0)" if lo <= 0 <= hi else (
            f"{a} devant" if m > 0 else f"{b} devant")
        v2[f"{a} − {b}"] = {"diffs": diffs, "moyenne": m, "IC": [lo, hi], "verdict": verdict}
        print(f"  V2 {b} − {a} : {m:+.4f} IC [{lo:+.4f} ; {hi:+.4f}] → {verdict}")

    # V4 (descriptif) — hésitation en lettres + pente d'échelle
    hesitation = {v: math.exp(-min(v1[v]["moyenne"], compteur)) for v in VARIANTES}
    hesitation["compteur"] = math.exp(-compteur)
    ecart = min(v1[v]["moyenne"] for v in VARIANTES) - compteur
    pentes = {"fr1m_b18000": 0.0064, "fr5m_v2_b5400": 0.2517, "fr5m_v2_b18000": 0.0666}
    print(f"  V4 hésitation (lettres) : " + ", ".join(f"{k} {x:.2f}" for k, x in hesitation.items()))
    print(f"  V4 écart réseau↔compteur à l'échelle : {ecart:+.4f} "
          f"(pentes mesurées : {pentes})")

    sortie = {"V1": v1, "V2": v2, "V3_garde_ok": v3_ok, "V3_problemes": pb,
              "V4": {"hesitation_lettres": hesitation, "ecart_reseau_compteur": ecart,
                     "pentes_references": pentes},
              "compteur_c12": compteur}
    with open(os.path.join(D, "c15_analyse.json"), "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=1, ensure_ascii=False)
    with open(os.path.join(RACINE, "propositions", "RESULTATS_C15_brut.md"), "w",
              encoding="utf-8") as f:
        f.write("# Résultats bruts C15 (GitHub Actions)\n\n> Sortie automatique de "
                "scripts/analyse_c15.py, à lire avec propositions/PROTOCOLE_C15.md.\n\n```\n"
                + "\n".join([f"{v:<12} test_best {' '.join(f'{x:.4f}' for x in v1[v]['test_best'])}"
                             f" | moy {v1[v]['moyenne']:.4f}" for v in VARIANTES])
                + f"\ncompteur C12-V3 : {compteur:.4f}\n```\n")
    print("\nanalyse écrite : results/c15_analyse.json + propositions/RESULTATS_C15_brut.md")
    if not v3_ok:
        print("GARDE V3 : PROBLÈMES →", pb)


if __name__ == "__main__":
    main()
