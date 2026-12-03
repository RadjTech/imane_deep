#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Petit-essai C15 : s/pas médian + RAM pic d'un essai (mesures de calibrage GitHub).

  python3 scripts/c15_petit.py results/c15essai_smax_s911
"""
import csv
import json
import os
import sys

d = sys.argv[1]
lignes = list(csv.reader(open(os.path.join(d, "temps_pas.csv"))))[1:]
t = [float(r[1]) for r in lignes]
deltas = sorted(b - a for a, b in zip(t, t[1:]))
r = json.load(open(os.path.join(d, "resume.json"), encoding="utf-8"))
med = deltas[len(deltas) // 2] if deltas else float("nan")
print(f"{os.path.basename(d)} : {med:.2f} s/pas médian (lot {r['lot']}), "
      f"RAM pic {r['ram_pic_mo']:.0f} Mo, {r['secondes_par_pas']:.2f} s/pas brut")
