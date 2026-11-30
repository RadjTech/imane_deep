# Protocole C12 — corpus élargi « français plus large » (fr100m)

**Daté et commité AVANT toute construction** (discipline du dépôt). Fait suite à
`PLAN_ECHELLE.md` (objectif choisi par l'utilisatrice : palier gratuit 20-40 M de
boutons, domaine français élargi, GitHub Actions — limite **6 h par essai** intégrée
au plan C15).

## 1. Sources

- Uniquement **fr.wikisource.org** (gutenberg.org inaccessible depuis le bac à sable,
  503 persistant — consigné depuis la relève).
- Liste : `scripts/liste_oeuvres_fr_large.py` (118 œuvres + 4 de test), garde-fou
  intégré : **personne mort après 1910**, **zéro auteur commun corpus/test**.
- Genres : romans, essais, histoire, sciences, voyages, XVIIIᵉ siècle (part modérée).
  Pas de traductions, pas de poésie, pas de théâtre (règles de la relève, inchangées).
- Collecte : `scripts/collecteur_echelle.py` (fonctions éprouvées du collecteur de
  relève : résolution titres/redirections, sous-pages, pauses ; reprise après
  interruption ; échecs consignés dans `collecte_echelle.log` — corrigés par vagues,
  aucun titre inventé).

## 2. Construction (après collecte complète)

Même pipeline d'hygiène que fr1m/fr5m_v2 : nettoyage `nettoyer_sources.py`
(`--anti-repets`), **plafond 20 % par auteur** (`--max-par-auteur`), découpe
dans les mêmes proportions que fr5m_v2 (convention du dépôt), sorties :
- `data/fr100m/` (corpus d'entraînement + validation, même structure que `fr5m_v2/`) ;
- `data/test_oeuvres_echelle.txt` (œuvres COMPLÈTES d'auteurs ABSENTS du corpus :
  Erckmann-Chatrian, Barbey d'Aurevilly — jamais mélangés) ;
- `data/SOURCES.md` complété (titre, auteur, année de mort, SHA-256 de chaque source).

## 3. Critères pré-enregistrés (avant toute mesure de modèle)

| # | Énoncé | Seuil |
|---|---|---|
| **C12-V1** (descriptif) | taille finale du corpus nettoyé | visée ≥ 60 M car. ; si < 40 M → **vague de collecte complémentaire** (liste bis) avant tout modèle |
| **C12-V2** (garde) | `verifier_corpus.py` sur fr100m | conforme : 0 copie avec le test, plafond par auteur respecté, comptes cohérents |
| **C12-V3** (descriptif) | n-gramme de référence (compteur) entraîné sur fr100m, lu sur val et sur `test_oeuvres_echelle` | consigné dans `results/c12_ngram_fr100m.json` — référence pour tous les modèles C13-C15 |

## 4. Interdits rappelés

Aucun chiffre inventé ; critères non modifiables après voir les résultats ; les corpus
existants (fr1m, fr5m, fr5m_v2, test_oeuvres*) intouchables ; « établi » uniquement à
≥ 3 seeds ; le test n'est lu qu'après décision de construction définitive.
