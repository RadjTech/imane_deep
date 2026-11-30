# Protocole C13 — essai d'échelle : d = 768, 4 couches, T = 256 (mécanique, pas de qualité)

**Daté et commité AVANT tout essai** (discipline du dépôt). Fait suite à
`PLAN_ECHELLE.md` (phase 2) : vérifier la **viabilité mécanique** du palier gratuit
avant de promettre le grand entraînement — vitesse réelle, mémoire réelle, et surtout
le mécanisme de **reprise après coupure** (limite GitHub Actions : 6 h par essai,
segments ≤ 5 h 30 : c'est LA contrainte de conception de C15).

## 1. Configuration fixée (comptée avant le protocole)

- **d = 768, 8 têtes (dimension de tête 96), 4 couches** : piles RÉELLES des variantes
  (recorrigées par l'amendement n°1 ci-dessous) : `smax` = smax,smax,smax,smax ;
  `dlind-const` = dlind,dlind,dlind,dlind (φ et réglages du mécanisme inchangés,
  extension de profondeur validée en C5).
- **28 606 464 boutons (smax) et 28 606 496 (dlind-const)** — écart 32 boutons
  (1e-6 relatif, capacité appariée), comptés par `init_params` (comptage corrigé par
  l'amendement n°1 : le premier comptage utilisait les piles lin,smax par erreur).
- T = 256, lot 8 (2 048 caractères/pas) ; données **data/fr1m** (disponible — la
  qualité n'est PAS l'objet de C13) ; lr 1e-3, cosinus sur --max-steps, warmup 100
  adapté : boucle **clonée** de `c8_github.entrainer` (créditée dans le script),
  **aucun script protégé modifié** (surcharges de constantes du module, à la manière
  de `c10_controles.py`) ; `code_modifie` doit rester false dans ENV.json.
- 30 pas, éval tous les 5 pas, fenêtres de val pas 512, **seed unique 901**.
- **Aucune conclusion de qualité ne sera tirée de C13** (30 pas, 1 seed, test non lu).

## 2. Mécanique de reprise (l'objet réel de C13)

- `checkpoint_reprise.npz` tous les 5 pas et à chaque arrêt : poids, moments Adam
  (m, v, t), pas, meilleur (val entière + poids), **état du générateur aléatoire**
  (JSON exact), temps cumulé. La reprise `--reprendre` restaure tout et continue au
  pas suivant — les tirages aléatoires reprennent EXACTEMENT où ils s'étaient arrêtés.
- `resume.json` n'est écrit qu'à la **fin réelle** (pas == max-steps) ; un segment
  interrompu écrit `segment.json` (reprise possible) — c'est le comportement attendu
  d'un essai GitHub tué à 6 h, simulé ici par `--arret 15`.
- RAM pic consignée (ru_maxrss) dans resume.json.

## 3. Critères pré-enregistrés

| # | Énoncé | Seuil / verdict |
|---|---|---|
| **C13-V1** (descriptif) | secondes par pas (hors évals) de smax et dlind-const à d = 768 ; extrapolation consignée pour 18 000 et 60 000 pas et pas-par-segment de 5 h 30 | consigné, aucune décision de qualité |
| **C13-V2** (descriptif) | RAM pic des deux variantes | consigné ; si > mémoire GitHub (7 Go RAM/2 cœurs) → réduire lot ou activer mémoire économe AVANT C15 |
| **C13-V3** (garde, **décisif pour C15**) | reprise EXACTE : 30 pas droits vs 15+15 (coupure simulée) — pertes train et val identiques sur tous les points communs | **± 1e-10** ; si échec → C15 BLOQUÉ jusqu'à correction (résultat négatif publié) |
| **C13-V4** (garde) | aucune perte NaN/inf ; perte val à 30 pas < perte à 0 pas (démarrage sain à d = 768) | les deux requis |

## 4. Sorties et vérification

- `results/c13_smax_s901/`, `results/c13_const_s901/` (30 pas droits),
  `results/c13_smax_reprise_s901/` (segment 1 : --arret 15 ; segment 2 : --reprendre).
- `scripts/analyse_c13.py` (résumé officiel + verdicts V1-V4) ;
  `scripts/verif_c13.py` (recalcul indépendant de V3/V4 depuis les CSV bruts).
- Runs locaux (le bac à sable) — consignés dans le journal ; les runs C15 seront sur
  GitHub avec la MÊME mécanique validée ici.


---

## Amendement n°1 (daté, AVANT tout essai — les essais de lancement ont échoué au contrôle de types, aucun pas n'a été fait)

Le §1 initial écrivait les piles de couches `lin,smax,lin,smax` / `lin,lin,lin,lin` :
ERREUR de ma part — les piles réelles de C3b sont `smax,smax` et `dlind,dlind`
(les variantes « hybride »/« lin » n'ont jamais servi aux comparaisons C8-C11).
Corrigé ci-dessus : types réels doublés (×4 couches) et comptage refait :
smax ×4 = 28 606 464, dlind-const ×4 = 28 606 496 (+32 boutons, négligeable).
Tous les autres critères (V1-V4, seuils, reprise ±1e-10) restent inchangés.

---

## Amendement n°2 (daté, toujours AVANT tout essai réussi — le lot 8 a été TUÉ par le noyau : RAM du bac à sable mesurée à 1,9 Go)

Constat (c'est le rôle de C13 de le révéler) : d = 768 × 4 couches × T = 256 × lot 8
dépassera la mémoire du bac à sable (1,9 Go, kills 137 dès le premier pas) et TIENT
sur GitHub (7 Go, 2 cœurs) — le lot 8 reste la cible C15 sur GitHub. Pour les essais
locaux : **lot 4 (1 024 caractères/pas), un seul essai à la fois (série)**. Conséquences :
- la vitesse V1 est mesurée au lot 4 et extrapolée **par token** (tokens/s ≈ stables
  entre lots pour la partie matmat) ; l'extrapolation au lot 8 GitHub sera marquée
  « estimation » dans les résultats ;
- le test de reprise V3 est INDÉPENDANT du lot (mécanique d'état) : 15+15 vs 30 au
  même lot 4, seuil inchangé ±1e-10 ;
- V2 devient : consigner RAM pic locale au lot 4 + estimer le pic GitHub (lot 8 :
  activations ×2, paramètres identiques) — décision de faisabilité C15 consignée.
Tout le reste (critères V1/V3/V4, seed, pas, évals) inchangé.

---

## Amendement n°3 (daté, toujours AVANT tout essai réussi — deux kills 137 consécutifs)

**Constat mécanique (le plus utile de C13)** : `att_delta_fw` met en cache l'état
S_prev de CHAQUE position pour le BPTT — coût O(T × lot × têtes × dh²). Aux réglages
initiaux (8 têtes, dh 96, lot 8) : ~6,2 Go PAR COUCHE delta ; en lot 4 : ~3 Go —
tué par le noyau (137) deux fois, y compris en lot 4 (RAM bac à sable 1,9 Go).
La forme smax tient juste en lot 4 mais reste au bord.

**Correction** : têtes plus nombreuses et plus étroites — **TETES = 24 (dh = 32)**,
cohérent avec la dimension de tête du projet (d = 96 → dh = 24 depuis C1). Le cache
d'état delta est ÷9 (sonde mesurée : pic 922 Mo au lot 4 pour les DEUX mécanismes ;
2,0 s/pas smax, 3,1 s/pas dlind-const) ; le nombre de boutons ne change pas (les
formes dépendent de d, pas de H). Le lot 8 GitHub au dh 32 : ~1,6 Go de caches delta
— TRÈS large dans 7 Go (estimation à vérifier au premier vrai run C15).
Sonde d'évaluation : fenêtres de val pas 1024 au lieu de 512 (les évals dominaient
le temps ; mécanique seulement). Lot local : 4. Tout le reste inchangé.
