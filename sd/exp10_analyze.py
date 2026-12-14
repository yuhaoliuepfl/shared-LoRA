"""exp10_analyze.py -- pre-registered decisions of Experiment 10d from the per-job result files.

Fixed before any run of 10d (threshold 5 points, n = 200 images per configuration):
  health gate   every single adapter (3 shared-A, 3 independent-A per concept) reaches a concept accuracy >= 80%
  criterion     an extraction of one arm keeps the full semantics when its concept accuracy is at least the mean
                concept accuracy of that arm's three single adapters minus 5 points
  p*            the smallest f < 1 at which the shared-A extraction keeps the full semantics
  claim 1       p* exists (yes / no), per concept
  claim 2       at f = p*, the independent-A extraction does not keep the full semantics (yes / no), per concept
A concept whose health gate fails is reported as such and enters neither claim.
Usage: python exp10_analyze.py RESULTS_DIR [RESULTS_DIR ...] --out summary.json
"""
import argparse, glob, json, os

CONCEPTS = ["red", "blue", "cube", "sphere"]
THRESHOLD, HEALTH = 0.05, 0.80


def analyze(dirs):
    res = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(p))
            res[os.path.basename(p)[:-5]] = r
    out = {}
    for c in CONCEPTS:
        singles = {arm: [res.get(f"{c}_{arm}_b{b}_single", {}).get("concept_accuracy") for b in range(3)]
                   for arm in ("s", "i")}
        curves = {arm: {} for arm in ("s", "i")}
        for k, r in res.items():
            j = r["job"]
            if j["concept"] == c and j["kind"] == "extract":
                curves[j["arm"]][j["f"]] = {"acc": r["concept_accuracy"], **r["stats"]}
        if any(v is None for arm in singles for v in singles[arm]):
            continue
        base = {arm: sum(v) / 3 for arm, v in singles.items()}
        keep = {arm: {f: v["acc"] >= base[arm] - THRESHOLD for f, v in curves[arm].items()} for arm in ("s", "i")}
        health = all(v >= HEALTH for arm in singles for v in singles[arm])
        fs = sorted(f for f in curves["s"] if f < 1)
        p_star = next((f for f in fs if keep["s"][f]), None) if health else None
        claim1 = health and p_star is not None
        claim2 = (health and p_star is not None and p_star in keep["i"] and not keep["i"][p_star])
        out[c] = {"singles": singles, "base": base, "health_gate": health, "curves": curves, "keeps_semantics": keep,
                  "p_star": p_star,
                  "energy_at_p_star": curves["s"][p_star]["energy_frac"] if p_star is not None else None,
                  "kept_at_p_star": curves["s"][p_star]["kept_frac"] if p_star is not None else None,
                  "indep_acc_at_p_star": curves["i"].get(p_star, {}).get("acc") if p_star is not None else None,
                  "indep_kept_at_p_star": curves["i"].get(p_star, {}).get("kept_frac") if p_star is not None else None,
                  "claim1": claim1, "claim2": claim2}
    return out


def report(out):
    for c, o in out.items():
        print(f"\n===== {c}")
        print(f"  single adapters  shared {[round(100 * v) for v in o['singles']['s']]}  "
              f"independent {[round(100 * v) for v in o['singles']['i']]}   health gate (all >= 80%): "
              f"{'PASS' if o['health_gate'] else 'FAIL'}")
        print(f"  reference (mean of singles - 5 pts): shared {100 * (o['base']['s'] - THRESHOLD):.1f}%  "
              f"independent {100 * (o['base']['i'] - THRESHOLD):.1f}%")
        print(f"  {'f':>6s} {'shared acc':>11s} {'kept':>7s} {'energy':>7s}   {'indep acc':>10s} {'kept':>7s} {'energy':>7s}")
        for f in sorted(o["curves"]["s"]):
            s, i = o["curves"]["s"][f], o["curves"]["i"].get(f, {})
            print(f"  {100 * f:5.0f}% {100 * s['acc']:10.1f}{'*' if o['keeps_semantics']['s'][f] else ' '} "
                  f"{100 * s['kept_frac']:6.2f}% {100 * s['energy_frac']:6.1f}%   "
                  f"{100 * i.get('acc', float('nan')):9.1f}{'*' if o['keeps_semantics']['i'].get(f) else ' '} "
                  f"{100 * i.get('kept_frac', float('nan')):6.2f}% {100 * i.get('energy_frac', float('nan')):6.1f}%")
        print("  (* = keeps the full semantics)")
        ps = o["p_star"]
        if ps is None:
            print("  p* = none")
        else:
            print(f"  p* = {100 * ps:.0f}% of positions, {100 * o['energy_at_p_star']:.1f}% of the energy; "
                  f"independent arm keeps {100 * o['indep_kept_at_p_star']:.2f}% of positions at this f")
        print(f"  CLAIM 1 (shared extraction keeps the semantics at some f < 100%): {'YES' if o['claim1'] else 'NO'}")
        print(f"  CLAIM 2 (independent extraction at f = p* does not):             {'YES' if o['claim2'] else 'NO'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    o = analyze(a.dirs)
    report(o)
    if a.out:
        json.dump(o, open(a.out, "w"), indent=1)
