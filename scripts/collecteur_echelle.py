#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collecte wikisource du corpus élargi (C12, PLAN_ECHELLE.md) — déterministe et resumable.

Réutilise les fonctions éprouvées du collecteur de relève (/home/user/recuperer_wikisource.py :
résolution de titres/redirections, sous-pages automatiques, extraction <p>, pauses). Pour
CHAQUE œuvre : essaie le titre principal puis les alternatives ; saute les œuvres déjà
collectées (> 10 Ko) ; consigne les échecs sans arrêter la série.

Sorties (HORS dépôt) :
  --sortie-corpus  /home/user/sources_brut_echelle/   (œuvres d'entraînement)
  --sortie-test    /home/user/sources_brut_test_echelle/ (œuvres de test, auteurs distincts)

Journal : <sortie-corpus>/../collecte_echelle.log
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, "/home/user")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from recuperer_wikisource import page_paragraphs, sous_pages, titre_resolu  # noqa: E402
from liste_oeuvres_fr_large import OEUVRES, TEST_OEUVRES, verifie  # noqa: E402


def slug(auteur, titre):
    return re.sub(r"[^a-zA-Z]+", "_", f"{auteur}_{titre}")[:60].strip("_")


def collecter_une(auteur, mort, titre, alts, sortie, pause_page, pause_oeuvre):
    chemin = os.path.join(sortie, slug(auteur, titre) + ".txt")
    if os.path.exists(chemin) and os.path.getsize(chemin) > 10000:
        return ("déjà", len(open(chemin, encoding="utf-8").read()), chemin)
    erreurs = []
    for candidat in [titre] + list(alts or []):
        try:
            vrai = titre_resolu(candidat)
            pages = sous_pages(vrai)
            if len(pages) <= 1:
                pages = [vrai]
            paras = []
            for p in pages:
                pp, _ = page_paragraphs(p)
                paras += pp
                time.sleep(pause_page)
            texte = "\n\n".join(paras) + "\n"
            if len(texte) < 30000:
                raise RuntimeError(f"texte trop court ({len(texte)} car.) via « {candidat} »")
            with open(chemin, "w", encoding="utf-8", newline="\n") as f:
                f.write(texte)
            time.sleep(pause_oeuvre)
            return ("ok", len(texte), chemin)
        except Exception as e:
            erreurs.append(f"« {candidat} » : {type(e).__name__} {e}")
            time.sleep(1.0)
    return ("échec", 0, "; ".join(erreurs))


def main():
    ap = argparse.ArgumentParser(description="Collecte wikisource du corpus élargi")
    ap.add_argument("--sortie-corpus", default="/home/user/sources_brut_echelle")
    ap.add_argument("--sortie-test", default="/home/user/sources_brut_test_echelle")
    ap.add_argument("--pause-page", type=float, default=0.8)
    ap.add_argument("--pause-oeuvre", type=float, default=2.0)
    ap.add_argument("--seulement-corpus", action="store_true", help="ignore le jeu de test")
    ap.add_argument("--seulement", default="", help="sous-chaîne de titre : ne collecter que ça")
    a = ap.parse_args()

    pb = verifie()
    if pb:
        print("GARDE-FOU LISTE :", pb)
        sys.exit(1)
    for d in (a.sortie_corpus, a.sortie_test):
        os.makedirs(d, exist_ok=True)
    journal = open(os.path.join(os.path.dirname(a.sortie_corpus.rstrip("/")), "collecte_echelle.log"),
                   "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        journal.write(msg + "\n")
        journal.flush()

    total = 0
    n_ok = n_deja = n_echec = 0
    jobs = [("corpus", *e) for e in OEUVRES]
    if not a.seulement_corpus:
        jobs += [("test", *e) for e in TEST_OEUVRES]
    for ou, auteur, mort, titre, *reste in jobs:
        alts = reste[0] if reste else []
        if a.seulement and a.seulement.lower() not in titre.lower():
            continue
        sortie = a.sortie_corpus if ou == "corpus" else a.sortie_test
        try:
            etat, taille, info = collecter_une(auteur, mort, titre, alts, sortie,
                                               a.pause_page, a.pause_oeuvre)
        except Exception as e:
            etat, taille, info = "échec", 0, f"exception hors œuvre : {type(e).__name__} {e}"
        if etat == "ok":
            n_ok += 1
            total += taille
            log(f"[ok] {ou} {auteur} (m. {mort}) — {titre} : {taille:,} car. (total {total:,})")
        elif etat == "déjà":
            n_deja += 1
            log(f"[déjà] {ou} {auteur} — {titre} : {taille:,} car.")
        else:
            n_echec += 1
            log(f"[ÉCHEC] {ou} {auteur} — {titre} → {info}")
    log(f"FIN : {n_ok} collectées, {n_deja} déjà là, {n_echec} échec(s), {total:,} car. nouveaux")


if __name__ == "__main__":
    main()
