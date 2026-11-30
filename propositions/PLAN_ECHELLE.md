# Plan d'échelle — vers le modèle gratuit de 20-40 M de boutons (décidé par l'utilisatrice, 2026-11-27)

> Objectif choisi : **palier gratuit** (pas la taille Qwen — hors budget), domaine
> **français plus large** (prose + essais + histoire + sciences, auteurs morts avant
> 1910, pas de traductions), entraînement **GitHub Actions gratuits**. Ce plan est
> commité avant la phase de collecte ; chaque phase aura son protocole daté avant ses
> calculs. Philosophie inchangée : tout mesuré, rien d'inventé, protocoles avant runs.

## 0. Rappels chiffrés (décision)

- Un « petit Qwen » (0,5 Md de boutons) ≈ 147 années-processeur : **hors philosophie**.
- Le palier gratuit réaliste : **20-40 M de boutons**, corpus **~100 M de caractères**,
  ~300 M de caractères vus ≈ **600 h-processeur** (extrapolation mesurée depuis C8 :
  6,6e12 unités N·D en 0,45 h) ≈ **1-2 nuits** réparties sur 10-20 machines gratuites.
- Le code est déjà paramétrable (d, couches, T, T_max sont des arguments) ; ce qui
  manque est de l'**ingénierie d'exécution**, pas du modèle : reprise après coupure
  (limite 6 h des ordinateurs GitHub), chaîne de poids au-delà de 100 Mo (artefacts),
  calcul réparti (moyennage périodique des poids entre machines, style EASGD).

## 1. Phases

| Phase | Quoi | Protocole | Statut |
|---|---|---|---|
| **C12 — données élargies** | ~100 œuvres (~120-160 M car. bruts) : romans + essais/histoire + sciences/voyages + XVIIIᵉ ; 2 auteurs de test neufs (Erckmann-Chatrian, Barbey d'Aurevilly) **tenus hors du corpus** ; nettoyage `--anti-repets`, `verifier_corpus.py`, n-gramme de référence | `PROTOCOLE_C12.md` avant construction | **collecte en cours** |
| **C13 — essai d'échelle** | d = 768, 4 couches, T = 256, lot 8 (~29 M de boutons) : 60 pas en local → vitesse et RAM réelles ; écriture de la **reprise après coupure** + test de reprise | `PROTOCOLE_C13.md` (3 amendements) | **terminé ✔** (RESULTATS_C13.md : reprise EXACTE 0.00e+00, RAM ✔, gouffre mémoire delta trouvé et contourné par dh=32) |
| **C14 — sonde de pente** | d = 384 et d = 768 à court budget sur fr1m : la pente qualité/boutons est-elle régulière ? | `PROTOCOLE_C14.md` | à venir |
| **C15 — le grand entraînement** | chaîne de segments **≤ 5 h 30** (limite GitHub Actions : **6 h par essai**, marge de sécurité) + reprise par chaîne d'artefacts + moyennage de poids entre machines ; fr100m ; référence compteur sur le même corpus | `PROTOCOLE_C15.md` avant lancement | à venir |

## 2. Risques connus (consignés d'avance)

1. Le **classement des mécanismes a changé à chaque échelle** (dlind à 11 Ko, smax à
   1 Mo, indiscernable à T = 256) : rien n'est préjugé à 29 M de boutons — c'est la
   question de C15.
2. L'essai de fumée (C13) peut révéler des gouffres NumPy (einsum à d = 768, activation
   RAM à T = 256 × lot 8 — à mesurer avant de promettre quoi que ce soit).
3. La collecte wikisource échoue sur certains titres (hubs, tomes, titres variés) : les
   échecs sont consignés et corrigés par vagues ; aucun titre inventé.
4. Le plafond 72 h local de la mission ne concerne pas la collecte (pause wikisource)
   ni GitHub Actions — comptées séparément et consignées.

## 3. Règles inchangées

Auteurs morts avant 1910 ; pas de traductions ; prose uniquement ; aucun auteur > 20 %
(`--max-par-auteur`) ; contrôle 0 copie ; test = œuvres complètes d'auteurs ABSENTS du
corpus ; SOURCES.md complet (SHA-256) ; protocoles avant runs ; résultats négatifs publiés.
