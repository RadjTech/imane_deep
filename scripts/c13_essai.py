#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C13 — essai d'échelle d=768 × 4 couches × T=256 avec REPRISE après coupure
(PROTOCOLE_C13.md, pré-enregistré et commité avant tout essai).

Boucle clonée de scripts/c8_github.py (entrainer) — ordre exact des opérations
conservé : pas → éval → sauvegarde → arrêt. Aucun script protégé modifié :
surcharges de constantes du module à la manière de c10_controles.py
(T=256, LOT=8, D=768, TETES=8, types étendus à 4 couches).

Ajouts C13 :
 - checkpoint_reprise.npz tous les --periode pas et à chaque arrêt : poids (P_),
   meilleurs poids (B_), moments Adam (M_/V_), compteur t, pas, temps cumulé,
   état EXACT du générateur aléatoire (JSON) ;
 - --reprendre : restaure tout et continue au pas suivant (tirages identiques) ;
 - resume.json écrit SEULEMENT à la fin réelle (pas == max-steps) ;
 - --arret N : simule une coupure (comme le hook arret_apres de c8_github) et
   écrit segment.json ;
 - RAM pic (ru_maxrss) consignée dans resume.json ;
 - TEST non lu (aucune conclusion de qualité en C13).

Exemples (protocole §4) :
  python3 scripts/c13_essai.py --variante smax --out-dir results/c13_smax_s901
  python3 scripts/c13_essai.py --variante dlind-const --out-dir results/c13_const_s901
  python3 scripts/c13_essai.py --variante smax --out-dir results/c13_smax_reprise_s901 --arret 15
  python3 scripts/c13_essai.py --variante smax --out-dir results/c13_smax_reprise_s901 --reprendre
"""
import argparse
import json
import os
import resource
import sys
import time

RACINE = os.environ.get("IMANE_RACINE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "experiments"))
sys.path.insert(0, os.path.join(RACINE, "scripts"))
import numpy as np  # noqa: E402
import hybrid_numpy as hn  # noqa: E402
import c3b_controles as cc  # noqa: E402
import c8_github as c8g  # noqa: E402

# --- surcharges C13 (PROTOCOLE_C13.md §1) : d=768, 8 têtes, 4 couches, T=256, lot 8 ---
c8g.T = 256
c8g.LOT = 8          # surchargé par --lot (amendement n°2)
c8g.D = 768
c8g.TETES = 24       # surchargé par --tetes (amendement n°3 : dh=32, cache d'état ÷9)


def etendre_types(variante):
    """Étend la variante à 4 couches en doublant sa pile RÉELLE (smax,smax → smax×4 ;
    dlind,dlind → dlind×4 — amendement n°1 du protocole) ; φ/clés normalisées/delta
    inchangés (extension de profondeur validée en C5)."""
    types, phi, nk, delta = cc.VARIANTES[variante]
    t = types.split(",")
    if len(t) != 2 or len(set(t)) != 1:
        raise SystemExit(f"pile inattendue pour l'extension 4 couches : {types}")
    cc.VARIANTES[variante] = (",".join(t + t), phi, nk, delta)


def sauver_reprise(chemin, P, opt, pas, meilleur, meilleurs, temps_cumule, rng, pas_best):
    d = {}
    for k, v in P.items():
        d["P_" + k] = v
    for k, v in opt.m.items():
        d["M_" + k] = v
    for k, v in opt.v.items():
        d["V_" + k] = v
    if meilleurs is not None:
        for k, v in meilleurs.items():
            d["B_" + k] = v
    d["_t"] = np.int64(opt.t)
    d["_pas"] = np.int64(pas)
    d["_meilleur"] = np.float64(meilleur)
    d["_pas_best"] = np.int64(pas_best)
    d["_temps"] = np.float64(temps_cumule)
    d["_rng"] = np.array(json.dumps(rng.bit_generator.state))
    np.savez_compressed(chemin, **d)


def charger_reprise(chemin, wd=0.05):
    z = np.load(chemin, allow_pickle=False)
    P = {k[2:]: z[k] for k in z.files if k.startswith("P_")}
    opt = hn.AdamW(P, wd=wd)
    for k in P:
        opt.m[k] = z["M_" + k]
        opt.v[k] = z["V_" + k]
    opt.t = int(z["_t"])
    meilleurs = {k[2:]: z[k] for k in z.files if k.startswith("B_")}
    etat = {"pas": int(z["_pas"]), "meilleur": float(z["_meilleur"]),
            "pas_best": int(z["_pas_best"]), "temps": float(z["_temps"]),
            "rng": json.loads(str(z["_rng"]))}
    return P, opt, meilleurs, etat


def charger_historique(chemin):
    h = []
    with open(chemin, encoding="utf-8") as f:
        lignes = f.read().strip().split("\n")[1:]
    for l in lignes:
        p, pt, pv, pe, t = l.split(",")
        h.append((int(p), float(pt), float(pv), float(pe), float(t)))
    return h


def main():
    ap = argparse.ArgumentParser(description="Run C13 (d=768, 4 couches, T=256, reprise)")
    ap.add_argument("--variante", choices=list(c8g.VARIANTES), required=True)
    ap.add_argument("--seed", type=int, default=901)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--pas-eval", type=int, default=512)
    ap.add_argument("--periode", type=int, default=5)
    ap.add_argument("--lot", type=int, default=8,
                    help="8 = cible GitHub (7 Go) ; 4 = bac à sable 1,9 Go (amendement n°2)")
    ap.add_argument("--tetes", type=int, default=24,
                    help="24 = amendement n°3 (dh=32, cache d'état delta ÷9) ; 8 = protocole initial")
    ap.add_argument("--arret", type=int, default=None)
    ap.add_argument("--reprendre", action="store_true")
    ap.add_argument("--data", default=os.path.join(RACINE, "data", "fr1m", "corpus.txt"))
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    c8g.LOT = a.lot    # amendement n°2
    c8g.TETES = a.tetes  # amendement n°3
    etendre_types(a.variante)
    os.makedirs(a.out_dir, exist_ok=True)
    fini = os.path.join(a.out_dir, "resume.json")
    if os.path.exists(fini):
        raise SystemExit(f"{a.out_dir} est déjà terminé (on n'écrase pas)")
    ck = os.path.join(a.out_dir, "checkpoint_reprise.npz")
    if a.reprendre and not os.path.exists(ck):
        raise SystemExit("--reprendre mais pas de checkpoint_reprise.npz — reprise impossible")
    if not a.reprendre and not os.path.exists(os.path.join(a.out_dir, "ENV.json")):
        env = c8g.infos_env()
        env.update({"cycle": "c13", "d_model": c8g.D, "tetes": a.tetes, "couches": 4,
                    "T": c8g.T, "lot": a.lot, "corpus": "data/fr1m",
                    "protocole": "propositions/PROTOCOLE_C13.md"})
        with open(os.path.join(a.out_dir, "ENV.json"), "w", encoding="utf-8") as f:
            json.dump(env, f, indent=1, ensure_ascii=False)

    # --- préparation (cloné de c8g.entrainer) ---
    (types, phi, nk, delta), ids, n, stoi, itos, cfg = c8g.preparer(a.variante, a.data)
    tr, va = ids[:n], ids[n:]
    Xv, Yv = c8g.fenetres(va, a.pas_eval)
    rng = np.random.default_rng(a.seed)
    h, meilleur, meilleurs, pas_best = [], float("inf"), None, 0
    if a.reprendre:
        P, opt, meilleurs, etat = charger_reprise(ck)
        h = charger_historique(os.path.join(a.out_dir, "historique.csv"))
        meilleur, pas_best = etat["meilleur"], etat["pas_best"]
        rng.bit_generator.state = etat["rng"]
        t0 = time.time() - etat["temps"]
        debut = etat["pas"] + 1
        print(f"[reprise] au pas {etat['pas']} (t={etat['temps']:.0f}s, "
              f"meilleur {meilleur:.4f}@{pas_best})", flush=True)
    else:
        P = hn.init_params(len(itos), cfg, rng)
        opt = hn.AdamW(P, wd=0.05)
        t0 = time.time()
        debut = 0

    # --- boucle (ordre exact de c8g.entrainer : pas → éval → sauvegarde → arrêt) ---
    chemin_temps = os.path.join(a.out_dir, "temps_pas.csv")
    if not a.reprendre:
        with open(chemin_temps, "w", encoding="utf-8", newline="\n") as f:
            f.write("pas,temps_s\n")
    for pas in range(debut, a.max_steps + 1):
        lr = hn.taux_apprentissage(pas, 1e-3, 100, a.max_steps)
        x, y = hn.prendre_batch(tr, c8g.LOT, c8g.T, rng)
        _, perte, cache = hn.forward(P, cfg, x, y)
        g = hn.backward(P, cfg, cache, y)
        hn.clip_gradient(g, 1.0)
        opt.step(g, lr)
        with open(chemin_temps, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{pas},{time.time() - t0:.4f}\n")
        if pas % a.eval_every == 0 or pas == a.max_steps:
            pv = float(np.mean([hn.forward(P, cfg, *hn.prendre_batch(va, c8g.LOT, c8g.T, rng))[1]
                                for _ in range(10)]))
            pe = cc.eval_entiere(P, cfg, Xv, Yv, B=4)  # blocs réduits : pic RAM à d=768 (métrique identique, pondérée par tokens)
            h.append((pas, float(perte), pv, pe, time.time() - t0))
            print(f"{pas:>6} | train {float(perte):.4f} | val {pv:.4f} | "
                  f"val entière {pe:.4f} | {time.time() - t0:.0f}s", flush=True)
            with open(os.path.join(a.out_dir, "historique.csv"), "w", encoding="utf-8", newline="\n") as f:
                f.write("step,perte_train,perte_val,perte_val_entiere,temps_s\n")
                f.writelines(",".join(map(str, r)) + "\n" for r in h)
            if pe < meilleur:
                meilleur, pas_best = pe, pas
                meilleurs = {k: v.copy() for k, v in P.items()}
        if (pas % a.periode == 0) or (a.arret is not None and pas >= a.arret) or pas == a.max_steps:
            sauver_reprise(ck, P, opt, pas, meilleur, meilleurs, time.time() - t0, rng, pas_best)
        if a.arret is not None and pas >= a.arret:
            with open(os.path.join(a.out_dir, "segment.json"), "w", encoding="utf-8") as f:
                json.dump({"arret_a": pas, "reprise_possible": True,
                           "max_steps": a.max_steps}, f, indent=1, ensure_ascii=False)
            print(f"[coupure simulée au pas {pas}]", flush=True)
            return

    # --- fin réelle (resume.json seulement ici) ---
    np.savez_compressed(os.path.join(a.out_dir, "checkpoint.npz"), **P)
    if meilleurs is not None:
        np.savez_compressed(os.path.join(a.out_dir, "checkpoint_best.npz"), **meilleurs)
    ve = [r[3] for r in h]
    res = {"variante": a.variante, "types": types.split(","), "phi": phi, "seed": a.seed,
           "budget": a.max_steps, "d_model": c8g.D, "couches": 4, "tetes": a.tetes, "T": c8g.T, "lot": a.lot,
           "corpus": os.path.basename(os.path.dirname(os.path.abspath(a.data))),
           "params": sum(v.size for v in P.values()),
           "val_entiere_best": meilleur, "pas_best": pas_best,
           "val_entiere_final": ve[-1], "train_final": h[-1][1], "temps_total_s": h[-1][4],
           "secondes_par_pas": h[-1][4] / max(1, a.max_steps),
           "ram_pic_mo": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
           "reprise": bool(a.reprendre)}
    with open(os.path.join(a.out_dir, "resume.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("[fin]", flush=True)


if __name__ == "__main__":
    main()
