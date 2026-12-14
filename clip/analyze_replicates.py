"""
analyze_replicates.py -- is the diversity of independently initialized adapters, and the gain that weight
averaging draws from it, stable across several pairs, and does diversity predict the gain?

Three pairs per condition; the shared pairs use three different draws of A (seeds 0, 10, 20).
For every split and pair it measures, relative to the mean of the pair's two adapters:
  d_acc / d_loss of the weight average (wavg), of the output ensemble (oens), and of each adapter scaled to the
  norm of the average (scaled, the control for "the update is just smaller"), plus the prediction diversity
  (fraction of images where the two adapters disagree and one of them is right).
It prints mean +- std over the three pairs of each condition, and finally the correlation between diversity
and the weight-average gain over all pairs and all splits on which the adapters still work
(mean single accuracy >= --working).

Requires analyze_functional.py and analyze_mechanism.py in the same directory.

Usage:
  python analyze_replicates.py --runs <dir1> <dir2> --out /kaggle/working/analysis_rep
"""
import argparse, json, os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta
from analyze_mechanism import logits_of, metrics, global_norm

CONDITIONS = {
    "shared":      [("a0_d1", "a0_d2"), ("a10_d1", "a10_d2"), ("a20_d1", "a20_d2")],
    "independent": [("a1_d1", "a2_d2"), ("a3_d3", "a4_d4"), ("a5_d5", "a6_d6")],
    "only_A":      [("a1_d1", "a2_d1"), ("a3_d3", "a4_d3"), ("a5_d5", "a6_d5")],
}


def find(dirs, fname):
    for d in dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{fname} not found in {dirs}")


def mean_std(v):
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, s


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x) ** 0.5
    syy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more directories with trained adapters")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--splits", nargs="+", default=None, help="default: every split except train")
    ap.add_argument("--working", type=float, default=0.5, help="min mean single accuracy for the correlation")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)
    tags = sorted({t for pairs in CONDITIONS.values() for pr in pairs for t in pr})
    results, points = {}, []

    for task in args.tasks:
        ds = load_dataset(HF_IDS[task])
        splits = args.splits or ["test"] + sorted(s for s in ds if s not in ("train", "test"))
        text_emb = torch.load(find(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
        adapters = {t: load_adapter(find(args.runs, f"{task}_{t}.pt"))[0] for t in tags}
        names = list(adapters[tags[0]].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}
        print(f"===== {task}: {len(tags)} adapters, splits {splits}", flush=True)

        task_res = {}
        for split in splits:
            loader = DataLoader(HFImages(ds[split], tf), batch_size=256, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
            L, y = {}, None
            for t in tags:
                set_delta(clip, W0, adapters[t])
                L[t], y = logits_of(clip, loader, text_emb, device)
            split_res = {"single": {t: metrics(L[t], y) for t in tags}, "conditions": {}}
            print(f"[{task}/{split}]", flush=True)
            for cond, pairs in CONDITIONS.items():
                rows = []
                for a, b in pairs:
                    avg = {n: (adapters[a][n] + adapters[b][n]) / 2 for n in names}
                    rho = global_norm(avg) / (0.5 * (global_norm(adapters[a]) + global_norm(adapters[b])))
                    set_delta(clip, W0, avg)
                    mw = metrics(logits_of(clip, loader, text_emb, device)[0], y)
                    mo = metrics((L[a] + L[b]) / 2, y)
                    ms = []
                    for t in (a, b):
                        set_delta(clip, W0, {n: rho * adapters[t][n] for n in names})
                        ms.append(metrics(logits_of(clip, loader, text_emb, device)[0], y))
                    sm = {k: 0.5 * (split_res["single"][a][k] + split_res["single"][b][k]) for k in ("acc", "loss")}
                    sc = {k: 0.5 * (ms[0][k] + ms[1][k]) for k in ("acc", "loss")}
                    p1, p2 = L[a].argmax(-1), L[b].argmax(-1)
                    row = {"pair": [a, b], "rho": rho, "single_mean": sm,
                           "diversity": ((p1 != p2) & ((p1 == y) | (p2 == y))).float().mean().item(),
                           "disagree": (p1 != p2).float().mean().item(),
                           "d_acc_wavg": mw["acc"] - sm["acc"], "d_loss_wavg": mw["loss"] - sm["loss"],
                           "d_acc_oens": mo["acc"] - sm["acc"], "d_loss_oens": mo["loss"] - sm["loss"],
                           "d_acc_scaled": sc["acc"] - sm["acc"], "d_loss_scaled": sc["loss"] - sm["loss"]}
                    rows.append(row)
                    points.append({"task": task, "split": split, "cond": cond, **row})
                split_res["conditions"][cond] = rows
                agg = {k: mean_std([r[k] for r in rows]) for k in
                       ("diversity", "d_acc_wavg", "d_acc_oens", "d_acc_scaled", "d_loss_wavg")}
                acc_m = mean_std([r["single_mean"]["acc"] for r in rows])[0]
                f = lambda k, s=4: f"{agg[k][0]:+.{s}f}+-{agg[k][1]:.{s}f}"
                print(f"  {cond:12s} single acc {acc_m:.4f}  div {agg['diversity'][0]:.4f}+-{agg['diversity'][1]:.4f}  "
                      f"d_acc wavg {f('d_acc_wavg')}  oens {f('d_acc_oens')}  scaled {f('d_acc_scaled')}  "
                      f"d_loss wavg {f('d_loss_wavg')}", flush=True)
            task_res[split] = split_res
            with open(os.path.join(args.out, "replicates.json"), "w") as fh:
                json.dump({"results": results | {task: task_res}, "points": points}, fh, indent=1)
        set_delta(clip, W0, None)
        results[task] = task_res

    work = [p for p in points if p["single_mean"]["acc"] >= args.working]
    print(f"\n===== diversity vs gain over {len(work)} (pair, split) points with mean single acc >= {args.working}",
          flush=True)
    for gain in ("d_acc_wavg", "d_acc_oens", "d_acc_scaled"):
        x, yv = [p["diversity"] for p in work], [p[gain] for p in work]
        print(f"  diversity vs {gain:13s} Pearson {pearson(x, yv):+.3f}   Spearman {pearson(ranks(x), ranks(yv)):+.3f}",
              flush=True)
    for cond in CONDITIONS:
        sub = [p for p in work if p["cond"] == cond]
        if sub:
            print(f"  {cond:12s} n={len(sub):3d}  mean diversity {sum(p['diversity'] for p in sub) / len(sub):.4f}  "
                  f"mean d_acc wavg {sum(p['d_acc_wavg'] for p in sub) / len(sub):+.4f}  "
                  f"mean d_acc scaled {sum(p['d_acc_scaled'] for p in sub) / len(sub):+.4f}", flush=True)
    with open(os.path.join(args.out, "replicates.json"), "w") as fh:
        json.dump({"results": results, "points": points}, fh, indent=1)
    print("saved", os.path.join(args.out, "replicates.json"), flush=True)


if __name__ == "__main__":
    main()
