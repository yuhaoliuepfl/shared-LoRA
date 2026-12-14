"""
analyze_scaling.py -- how does merging S same-task adapters into one rank-r adapter behave as S grows?

Two pools of six adapters per task:
  shared       one draw of A (seed 0), six data orders     a0_d1 ... a0_d6
  independent  six draws of A, six data orders              a1_d1, a2_d2, a3_d3, a4_d4, a5_d5, a6_d6
For S = 2..6 and up to --max_subsets random subsets of size S from each pool, three merges are compared:
  dense    mean of the S full updates                       (rank up to S r, the reference)
  factor   s * mean(B) @ mean(A)                             (rank r)
  svd      best rank-r approximation of dense, computed from the stacked factors only (rank r)
plus weight-level diagnostics: energy of the dense average beyond rank r, and ||factor - dense|| / ||dense||.

Pre-registered expectations
  shared:      energy beyond r ~ 0 for every S; dense ~ factor ~ svd
  independent: energy beyond r grows with S; the accuracy cost of svd relative to dense grows with S;
               the factor merge breaks down

Requires analyze_functional.py, analyze_mechanism.py and analyze_lowrank.py in the same directory.

Usage:
  python analyze_scaling.py --runs <dir1> <dir2> ... --out /kaggle/working/analysis_scaling
"""
import argparse, itertools, json, os, random
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta
from analyze_mechanism import logits_of, metrics
from analyze_lowrank import svd_merge_from_factors, find, mean_std

POOLS = {
    "shared":      ["a0_d1", "a0_d2", "a0_d3", "a0_d4", "a0_d5", "a0_d6"],
    "independent": ["a1_d1", "a2_d2", "a3_d3", "a4_d4", "a5_d5", "a6_d6"],
}


def subsets(pool, S, k, seed):
    combos = list(itertools.combinations(pool, S))
    random.Random(seed * 100 + S).shuffle(combos)
    return combos[:k]


def build_merges(raw, deltas, members, names):
    s = raw[members[0]][1]["scaling"]
    r = raw[members[0]][1]["A"][names[0]].shape[0]
    dense, factor, svd, e_beyond, f_err = {}, {}, {}, [], []
    for n in names:
        Bs = [raw[m][1]["B"][n] for m in members]
        As = [raw[m][1]["A"][n] for m in members]
        dn = sum(deltas[m][n].double() for m in members) / len(members)
        fc = s * (sum(B.double() for B in Bs) / len(Bs)) @ (sum(A.double() for A in As) / len(As))
        Bp, Ap, sig = svd_merge_from_factors(Bs, As, s, r)
        dense[n], factor[n], svd[n] = dn.float(), fc.float(), (Bp @ Ap).float()
        e_beyond.append(((sig[r:] ** 2).sum() / (sig ** 2).sum()).item())
        f_err.append(((fc - dn).norm() / dn.norm()).item())
    return {"dense": dense, "factor": factor, "svd": svd}, \
           {"energy_beyond_r": sum(e_beyond) / len(e_beyond), "factor_rel_err": sum(f_err) / len(f_err)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_subsets", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)
    tags = sorted({t for pool in POOLS.values() for t in pool})
    results = {}

    for task in args.tasks:
        ds = load_dataset(HF_IDS[task])
        loader = DataLoader(HFImages(ds[args.split], tf), batch_size=256, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        text_emb = torch.load(find(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
        raw = {t: load_adapter(find(args.runs, f"{task}_{t}.pt")) for t in tags}
        deltas = {t: raw[t][0] for t in tags}
        names = list(deltas[tags[0]].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}
        print(f"===== {task}/{args.split}", flush=True)

        single = {}
        for t in tags:
            set_delta(clip, W0, deltas[t])
            L, y = logits_of(clip, loader, text_emb, device)
            single[t] = metrics(L, y)

        task_res = {"single": single, "rows": []}
        for cond, pool in POOLS.items():
            for S in range(2, len(pool) + 1):
                for members in subsets(pool, S, args.max_subsets, args.seed):
                    merges, diag = build_merges(raw, deltas, members, names)
                    ev = {}
                    for kind, delta in merges.items():
                        set_delta(clip, W0, delta)
                        L, y = logits_of(clip, loader, text_emb, device)
                        m = metrics(L, y)
                        ev[kind] = {"acc": m["acc"], "loss": m["loss"]}
                    sm = {k: sum(single[t][k] for t in members) / S for k in ("acc", "loss")}
                    row = {"cond": cond, "S": S, "members": list(members), **diag, "single_mean": sm, **ev}
                    task_res["rows"].append(row)
                    print(f"  {cond:12s} S={S} {','.join(members):48s} energy>r {diag['energy_beyond_r']:.4f}  "
                          f"factor_err {diag['factor_rel_err']:.4f} | single {sm['acc']:.4f}  "
                          f"dense {ev['dense']['acc']:.4f}  factor {ev['factor']['acc']:.4f}  "
                          f"svd {ev['svd']['acc']:.4f}", flush=True)
                with open(os.path.join(args.out, "scaling.json"), "w") as fh:
                    json.dump(results | {task: task_res}, fh, indent=1)
        set_delta(clip, W0, None)
        results[task] = task_res

        print(f"\n----- {task} summary (mean +- std over subsets; accuracy differences in percentage points)", flush=True)
        print(f"  {'cond':12s} {'S':>2s} {'n':>2s} {'energy>r':>16s} {'dense-single':>16s} "
              f"{'svd-dense':>16s} {'factor-dense':>16s}", flush=True)
        for cond in POOLS:
            for S in range(2, len(POOLS[cond]) + 1):
                rs = [x for x in task_res["rows"] if x["cond"] == cond and x["S"] == S]
                e = mean_std([x["energy_beyond_r"] for x in rs])
                g = mean_std([100 * (x["dense"]["acc"] - x["single_mean"]["acc"]) for x in rs])
                sv = mean_std([100 * (x["svd"]["acc"] - x["dense"]["acc"]) for x in rs])
                fc = mean_std([100 * (x["factor"]["acc"] - x["dense"]["acc"]) for x in rs])
                print(f"  {cond:12s} {S:2d} {len(rs):2d} {e[0]:8.4f}+-{e[1]:.4f} {g[0]:+8.2f}+-{g[1]:.2f}   "
                      f"{sv[0]:+8.2f}+-{sv[1]:.2f}   {fc[0]:+8.2f}+-{fc[1]:.2f}", flush=True)

    with open(os.path.join(args.out, "scaling.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "scaling.json"), flush=True)


if __name__ == "__main__":
    main()
