#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Liste des essais C15 pour GitHub Actions (jumeau de c11b_matrice.py).

  petit-essai : 2 essais de 200 pas (dossiers c15essai_*), pour mesurer s/pas et RAM
                réels au lot 8 sur les machines GitHub (PROTOCOLE_C15.md §2).
  complet     : les 9 essais du protocole (3 variantes × seeds 911, 922, 933,
                30 000 pas), dossiers results/c15_<variante>_s<seed>.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c8_github import VARIANTES  # noqa: E402

SEEDS = (911, 922, 933)
BUDGET = 30000
ORDRE = ["dlind-elu1", "dlind-const", "smax"]  # comme c11b_matrice


def essais(mode):
    if mode == "petit-essai":
        return [{"variante": v, "seed": SEEDS[0], "budget": 200,
                 "tag": f"c15essai_{v}_s{SEEDS[0]}"} for v in ("smax", "dlind-const")]
    if mode == "complet":
        assert all(v in VARIANTES for v in ORDRE)
        return [{"variante": v, "seed": s, "budget": BUDGET,
                 "tag": f"c15_{v}_s{s}"} for v in ORDRE for s in SEEDS]
    raise SystemExit("mode attendu : petit-essai ou complet")


if __name__ == "__main__":
    print("matrice=" + json.dumps({"include": essais(sys.argv[1] if len(sys.argv) > 1 else "")},
                                  separators=(",", ":")))
