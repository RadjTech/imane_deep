#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C15 — évaluation FINALE du test (une seule fois, à la toute fin, PROTOCOLE_C15.md).

Appelé par le job « evaluer » du workflow c15.yml à la DERNIÈRE vague, un essai par job :
charge le meilleur checkpoint de l'essai (artefact), reconstruit la configuration,
évalue le test de fr100m et les œuvres echelle (poids best ET final), écrit test.json
(mêmes clés que C8/C11b pour les outils).

  python3 scripts/c15_final.py --run-dir results/c15_smax_s911
"""
import argparse
import json
import os
import sys

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "experiments"))
sys.path.insert(0, os.path.join(RACINE, "scripts"))
import numpy as np  # noqa: E402
import hybrid_numpy as hn  # noqa: E402
import c8_github as c8g  # noqa: E402
from c15_controles import etendre_types  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Évaluation finale C15 (test lu une fois)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data", default=os.path.join(RACINE, "data", "fr100m", "corpus.txt"))
    ap.add_argument("--test", default=os.path.join(RACINE, "data", "fr100m", "test.txt"))
    ap.add_argument("--oeuvres", default=os.path.join(RACINE, "data", "test_oeuvres_echelle.txt"))
    a = ap.parse_args()
    for f in (a.data, a.test, a.oeuvres):
        if not os.path.exists(f):
            raise SystemExit(f"fichier absent : {f}")
    if os.path.exists(os.path.join(a.run_dir, "test.json")):
        raise SystemExit("test.json existe déjà (le test n'est lu qu'une fois)")
    res = json.load(open(os.path.join(a.run_dir, "resume.json"), encoding="utf-8"))
    variante = res["variante"]
    etendre_types(variante)
    _, ids, stoi, itos = hn.charger_donnees(a.data)
    compte = np.bincount(ids, minlength=len(itos))
    gardes = {itos[i] for i in range(len(itos)) if compte[i] >= c8g.MIN_COMPTE}
    cfg = {"vocab_size": len(itos), "d_model": 768, "n_head": 24,
           "types": c8g.cc.VARIANTES[variante][0].split(","), "block_size": c8g.T}
    final = dict(np.load(os.path.join(a.run_dir, "checkpoint.npz")))
    best = dict(np.load(os.path.join(a.run_dir, "checkpoint_best.npz")))
    sortie = {"variante": variante, "seed": res["seed"], "budget": res["budget"],
              "pas_best": res["pas_best"], "params": res["params"]}
    for nom, chemin in (("test", a.test), ("oeuvres", a.oeuvres)):
        with open(chemin, encoding="utf-8") as f:
            tids, inc = c8g.ids_texte(f.read(), stoi, gardes)
        for lib, poids in (("final", final), ("best", best)):
            sortie[f"{nom}_{lib}"] = float(hn.evaluer_fixe(poids, cfg, tids, c8g.T))
        sortie[f"{nom}_caracteres"] = int(len(tids))
        sortie[f"{nom}_inconnus"] = int(inc)
    with open(os.path.join(a.run_dir, "test.json"), "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=1, ensure_ascii=False)
    print("[test écrit]", os.path.join(a.run_dir, "test.json"), flush=True)


if __name__ == "__main__":
    main()
