# Protocole C13 — essai d'échelle : d = 768, 4 couches, T = 256 (mécanique, pas de qualité)

**Daté et commité AVANT tout essai** (discipline du dépôt). Fait suite à
`PLAN_ECHELLE.md` (phase 2) : vérifier la **viabilité mécanique** du palier gratuit
avant de promettre le grand entraînement — vitesse réelle, mémoire réelle, et surtout
le mécanisme de **reprise après coupure** (limite GitHub Actions : 6 h par essai,
segments ≤ 5 h 30 : c'est LA contrainte de conception de C15).

## 1. Configuration fixée (comptée avant le protocole)

- **d = 768, 4 têtes… 8 têtes (dimension de tête 96), 4 couches** :
  `smax` = lin,smax,lin,smax ; `dlind-const` = lin,lin,lin,lin (φ et réglages du
  mécanisme inchangés, extension de profondeur validée en C5).
- **28 606 464 boutons pour les DEUX mécanismes** (comptés par `init_params` avant
  écriture de ce protocole — capacité identique, 114 Mo en fp32).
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
