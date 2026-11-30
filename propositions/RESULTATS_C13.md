# Résultats C13 — essai d'échelle : le palier 28,6 M de boutons tient, et la reprise est EXACTE (2026-11-27)

> Protocole `PROTOCOLE_C13.md` (3 amendements datés AVANT tout essai réussi — les deux
> kills mémoire ont servi à diagnostiquer, aucun critère changé après voir des résultats).
> Vérification indépendante `scripts/verif_c13.py` : **CONCORDANTE**. Runs locaux (bac à
> sable 1,9 Go), **lot 4** (amendement n°2), TETES = 24 / dh = 32 (amendement n°3),
> T = 256, 4 couches, 30 pas, seed 901, données fr1m — **aucune conclusion de qualité**
> (le test n'a pas été lu).

## 1. Ce que C13 devait apprendre — et a appris

1. **Le gouffre mémoire est trouvé et réparé** : le cache BPTT de `att_delta_fw` garde
   l'état de CHAQUE position → O(T × lot × têtes × dh²) ; aux réglages initiaux
   (8 têtes, dh 96, lot 8) cela faisait ~6,2 Go PAR COUCHE delta — tué par le noyau
   (137), même en lot 4 ; les évals par blocs de 16 fenêtres faisaient un pic de
   ~400 Mo à d = 768. Corrections (sans toucher aux scripts protégés) : **têtes
   étroites (24, dh 32 — cohérent avec le dh 24 du projet)**, lot 4 en local, évals
   par blocs de 4.
2. **Le palier tient** : RAM pic mesurée **1 320 Mo (smax) / 1 258 Mo (dlind-const)**
   au lot 4 dans 1,9 Go — et ~×2 au lot 8 GitHub ⇒ ~2,6-3 Go << 7 Go disponibles :
   **le lot 8 (2 048 car./pas) est viable sur GitHub** (estimation, à confirmer au
   premier run C15).
3. **Vitesse réelle** (lot 4, hors évals) : **smax 2,05 s/pas**, **dlind-const 3,31
   s/pas** (~500 / ~310 caractères/s). En hésitation d'échelle : le mécanisme simple
   est 1,6× plus lent par pas ici (rappel C9 : mais état 0,8 Ko et vitesse constante
   en contexte long — le croisement dépend du contexte).
4. **REPRISE EXACTE (V3, le verdict décisif pour C15)** : 30 pas droits vs 15+15 avec
   coupure simulée — **écart max 0.00e+00** (pas même 1e-10 !) sur les 7 points communs
   (train, val, val entière). Le mécanisme checkpoint + état du générateur aléatoire
   restitue l'entraînement **bit à bit**. La chaîne de segments GitHub ≤ 5 h 30 est
   donc fondée.
5. **Démarrage sain** (V4) : aucune perte non finie ; val 4,14 → 2,56 (smax) et
   4,42 → 2,50 (dlind-const) en 30 pas.

## 2. Tableau officiel (resume.json + analyse)

| | smax | dlind-const |
|---|---|---|
| boutons réels (vocabulaire fr1m) | 28 621 056 | 28 621 152 |
| s/pas hors évals (lot 4) | 2,05 | 3,31 |
| RAM pic (lot 4) | 1 320 Mo | 1 258 Mo |
| extrapolation 18 000 pas (lot 4) | 10,2 h ≈ 2-3 segments | 16,5 h ≈ 3 segments |
| extrapolation 60 000 pas (lot 4) | 34,1 h ≈ 7 segments | 55,1 h ≈ 10 segments |

Extrapolations **par token** (le lot 8 GitHub double les caractères/pas pour ~×2 le
coût par pas) ; compte réel légèrement supérieur au comptage du protocole
(28 606 464 compté avec un vocab approximatif — écart bénin, consigné).

## 3. Conséquences pour C15 (prochaine phase)

- La **chaîne de segments** (≤ 5 h 30, checkpoint_reprise.npz → artefact → reprise)
  est validée en mécanique ; l'enchaînement automatique se fera par déclencheur
  `workflow_run` (gratuit).
- Le **moyennage de poids entre machines** (3-5 entraînements en parallèle) reste le
  levier pour tenir « une nuit » au lieu de « une semaine » — à écrire dans le
  protocole C15 AVANT tout lancement.
- Le budget réaliste sur fr100m : ~60 000 pas au lot 8 (~123 M de caractères vus,
  ≈ 1,2 époque) ≈ 7-10 segments séquentiels, ~1,5-2 nuits, ou ~1 nuit avec 2-3
  travailleurs parallèles et moyennage.

## 4. Ce qui reste vrai des règles

Aucun chiffre inventé ; résultats négatifs consignés (les deux kills sont documentés
dans les amendements) ; scripts protégés intacts (`code_modifie` false dans ENV.json) ;
seeds ≥ 3 exigés pour dire « établi » en qualité — C15 les prévoira.
