# Protocole C15 — le grand entraînement gratuit : 28,6 M de boutons sur le français élargi

**Daté et commité AVANT la construction du corpus (C12) et avant tout run.** Fait suite
à `PLAN_ECHELLE.md` (phase 4) et à `RESULTATS_C13.md` (reprise EXACTE validée,
vitesse/RAM mesurées). Objectif : entraîner à l'échelle où l'alternative au bloc
attention softmax devient intéressante en absolu, **gratuitement**, et trancher le duel
des mécanismes à 28,6 M de boutons.

## 0. Conditions de faisabilité (vérifiées le jour de l'écriture)

- **Dépôt PUBLIC** (vérifié par l'API GitHub, HTTP 200 le 2026-11-27) → minutes Actions
  illimitées et gratuites sur les machines standard ; seule limite : **6 h par essai**
  (job) → segments ≤ 5 h 30 + reprise (`c13_essai.py`, validée EXACTE à 0.00e+00 en C13).
- Machines standard : 2 cœurs, 7 Go RAM → lot 8 viable (estimation C13 : ~3 Go).
- 20 essais en parallèle maximum (plan gratuit) : notre matrice = 9 essais par vague ✔.

## 1. Configuration fixée (mesurée en C13)

- d = 768, **24 têtes (dh 32)**, 4 couches (piles réelles ×2 : `smax,smax,smax,smax` /
  `dlind,dlind,dlind,dlind`), T = 256, **lot 8** (2 048 caractères/pas), lr 1e-3,
  warmup 100, cosinus sur --max-steps TOTAL (le plan de taux est le même pour tous les
  segments — recalculé depuis le pas courant, cf. reprise C13).
- Variantes : **smax** et **dlind-const** (le duel) — dlind-elu1 ajouté SI vague de
  budget supplémentaire décidée après coup (amendement, pas de shopping).
- Seeds **911, 922, 933** (neufs, jamais utilisés). Dossiers : `results/c15_<v>_s<seed>`.
- Données : **data/fr100m** (corpus C12, à construire) + `data/test_oeuvres_echelle.txt`.
- **Budget total 30 000 pas** (~61 M de caractères vus ≈ 1,5-2 époques du corpus visé
  30-40 M) ; règle d'extension pré-enregistrée : si pas_best == 30 000 dans ≥ 6/9 runs
  → amendement +15 000 pas (critères inchangés).

## 2. Mécanique des vagues (la limite 6 h par essai, par construction)

1. `scripts/c15_controles.py` : clone de `c13_essai.py` avec --data fr100m, écriture du
   resume.json à la fin du budget TOTAL (pas à la fin du segment), --segment-max-s
   (arrêt doux à l'horizon de temps : finit le pas en cours, sauvegarde, écrit
   segment.json). Les évals val restent tous les 600 pas (30 points sur le budget).
2. Workflow `.github/workflows/c15.yml` (mode petit-essai / complet) :
   - **petit-essai** : 2 essais × 200 pas sur GitHub → **mesure réelle s/pas et RAM au
     lot 8 sur les machines GitHub** → le nombre de pas par vague est calculé à partir
     de cette mesure (et consigné), marge 30 min ;
   - **complet** : chaque vague lance les 9 essais en parallèle (matrice), chacun
     reprend son `checkpoint_reprise.npz` de l'artefact de la vague précédente
     (`actions/download-artifact` par nom d'essai) et s'arrête à l'horizon ;
   - **chaînage automatique** : à la fin d'une vague, le job rassembleur compte les pas
     cumulés ; si < 30 000 → relance de la vague suivante via
     `gh workflow run c15.yml -f mode=complet` (permissions : actions: write) ;
     si ≥ 30 000 → évaluations finales (test lu UNE fois, comme toujours) ;
   - le robot GitHub committe les résultats de CHAQUE vague sur main (mécanisme C11b),
     y compris segment.json/historique — l'intégrité reste vérifiable pas à pas.
3. Coût estimé (à confirmer par le petit-essai) : ~4-5 s/pas smax, ~7-8 dlind-const au
   lot 8 → vague ≈ 4 500-3 800 pas ; ~7-8 vagues ≈ **38-45 h murales** pour le budget
   complet ; les 9 essais d'une vague tournent simultanément.

## 3. Critères pré-enregistrés

| # | Énoncé | Verdict |
|---|---|---|
| **C15-V1** (descriptif) | test_best par variante × seed sur le test de C12 + œuvres echelle ; écart au compteur (n-gramme C12-V3) | consigné ; hésitation en lettres exp(perte) |
| **C15-V2** | duel à l'échelle : dlind-const − smax (test_best, 3 seeds, IC bootstrap percentile 10 000) | descriptif si IC contient 0 ; « smax devant/derrière » si disjoint — formulation exacte consignée à l'analyse |
| **C15-V3** (garde) | intégrité : 9/9 ENV `cycle: c15`, code_modifie false, continuité des historiques entre segments (le 1er point d'un segment == le dernier du précédent, poids identiques), AUCUNE éval du test avant la fin | requis pour tout verdict |
| **C15-V4** (descriptif) | pente d'échelle : écart réseau↔compteur à 28,6 M/30k comparé aux pentes mesurées (C8/C11b à 0,25 M) | consigné — la question d'origine du projet : la pente favorable au réseau se poursuit-elle ? |

## 4. Interdits rappelés

Le test est lu une seule fois, à la fin (comme toujours) ; pas de critère changé après
voir les résultats ; « établi » exige ≥ 3 seeds (il y en a 3 exactement) ; pas de
moyennage de poids entre machines dans cette version (hors périmètre — serait un
amendement daté avec son propre critère) ; le plafond de stockage du bac à sable
impose : le robot ne commite que mesures et journaux (pas de npz — règle *.npz déjà
en place), et fr100m reste ≤ ~40 M de caractères (amendement C12 n°1).
