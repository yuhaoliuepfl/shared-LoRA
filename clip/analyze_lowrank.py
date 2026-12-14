"""
analyze_lowrank.py -- can two same-task LoRA adapters be merged into a single rank-r adapter without loss?

For every pair (three per condition: shared / independent / only_A) and every adapted matrix:

  dense    the average of the two full updates, (s B1 A1 + s B2 A2) / 2      -- rank up to 2r, the reference
  factor   the average of the factors, s * mean(B) @ mean(A)                  -- rank r
  svd      the best rank-r approximation of the dense average, computed from the factors only
           (QR of the stacked factors, SVD of a 2r x 2r matrix), never forming a d x d matrix  -- rank r

Weight-level diagnostics (no data):
  energy_beyond_r   share of the dense average's squared Frobenius norm outside its top-r singular directions
  factor_rel_err    ||factor - dense|| / ||dense||, which equals s ||(B1 - B2)(A1 - A2)|| / (4 ||dense||)

Function-level: accuracy and loss of single adapters, dense, factor and svd merges on the chosen splits.

Pre-registered expectations
  shared:      energy_beyond_r ~ 0, factor_rel_err small, dense ~ factor ~ svd
  independent: energy_beyond_r ~ 0.5, factor merge breaks down; whether svd loses accuracy is the open question

Requires analyze_functional.py and analyze_mechanism.py in the same directory.

Usage:
  python analyze_lowrank.py --runs <dir1> <dir2> --out /kaggle/working/analysis_lowrank [--splits test contrast ...]
"""
import argparse, json, os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta
from analyze_mechanism import logits_of, metrics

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


def svd_merge_from_factors(Bs, As, s, r):
    """best rank-r approximation of s * mean_i(B_i A_i), using only the factors.
    Returns (B', A', singular values of the full average)."""
    S = len(Bs)
    U = s * torch.cat(Bs, dim=1).double() / S            # d_out x (S r)
    V = torch.cat(As, dim=0).double().T                  # d_in  x (S r)
    Qu, Ru = torch.linalg.qr(U)
    Qv, Rv = torch.linalg.qr(V)
    Ut, sig, Vt = torch.linalg.svd(Ru @ Rv.T)            # (S r) x (S r) only
    sq = sig[:r].sqrt()
    Bp = Qu @ (Ut[:, :r] * sq)
    Ap = (sq[:, None] * Vt[:r]) @ Qv.T
    return Bp, Ap, sig


def mean_std(v):
    m = sum(v) / len(v)
    return m, ((sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--splits", nargs="+", default=["test"])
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
    results = {}

    for task in args.tasks:
        ds = load_dataset(HF_IDS[task])
        text_emb = torch.load(find(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
        raw = {t: load_adapter(find(args.runs, f"{task}_{t}.pt")) for t in tags}
        deltas = {t: raw[t][0] for t in tags}
        names = list(deltas[tags[0]].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}
        print(f"===== {task}", flush=True)

        # ---- merges and weight-level diagnostics (CPU, float64 for the decompositions)
        merges, diag = {}, {}
        for cond, pairs in CONDITIONS.items():
            for a, b in pairs:
                ra, rb = raw[a][1], raw[b][1]
                s = ra["scaling"]
                assert abs(rb["scaling"] - s) < 1e-12
                r = ra["A"][names[0]].shape[0]
                dense, factor, svd = {}, {}, {}
                e_beyond, f_err = [], []
                for n in names:
                    A1, A2, B1, B2 = ra["A"][n], rb["A"][n], ra["B"][n], rb["B"][n]
                    dn = (deltas[a][n] + deltas[b][n]).double() / 2
                    fc = s * ((B1 + B2).double() / 2) @ ((A1 + A2).double() / 2)
                    Bp, Ap, sig = svd_merge_from_factors([B1, B2], [A1, A2], s, r)
                    dense[n] = dn.float()
                    factor[n] = fc.float()
                    svd[n] = (Bp @ Ap).float()
                    e_beyond.append(((sig[r:] ** 2).sum() / (sig ** 2).sum()).item())
                    f_err.append(((fc - dn).norm() / dn.norm()).item())
                key = (cond, a, b)
                merges[key] = {"dense": dense, "factor": factor, "svd": svd}
                diag[key] = {"energy_beyond_r": sum(e_beyond) / len(e_beyond),
                             "factor_rel_err": sum(f_err) / len(f_err)}

        # ---- function-level evaluation
        task_res = {}
        for split in args.splits:
            loader = DataLoader(HFImages(ds[split], tf), batch_size=256, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
            single = {}
            for t in tags:
                set_delta(clip, W0, deltas[t])
                L, y = logits_of(clip, loader, text_emb, device)
                single[t] = metrics(L, y)
            rows = {c: [] for c in CONDITIONS}
            print(f"[{task}/{split}]", flush=True)
            for (cond, a, b), mg in merges.items():
                ev = {}
                for kind in ("dense", "factor", "svd"):
                    set_delta(clip, W0, mg[kind])
                    L, y = logits_of(clip, loader, text_emb, device)
                    ev[kind] = metrics(L, y)
                sm = {k: 0.5 * (single[a][k] + single[b][k]) for k in ("acc", "loss")}
                row = {"pair": [a, b], **diag[(cond, a, b)], "single_mean": sm,
                       **{k: {"acc": ev[k]["acc"], "loss": ev[k]["loss"]} for k in ev}}
                rows[cond].append(row)
                print(f"  {cond:12s} {a}-{b:7s} energy>r {row['energy_beyond_r']:.4f}  "
                      f"factor_err {row['factor_rel_err']:.4f} | single {sm['acc']:.4f}/{sm['loss']:.4f}  "
                      f"dense {ev['dense']['acc']:.4f}/{ev['dense']['loss']:.4f}  "
                      f"factor {ev['factor']['acc']:.4f}/{ev['factor']['loss']:.4f}  "
                      f"svd {ev['svd']['acc']:.4f}/{ev['svd']['loss']:.4f}", flush=True)
            print(f"  --- mean +- std over three pairs (acc difference relative to the dense average)", flush=True)
            for cond, rs in rows.items():
                e = mean_std([x["energy_beyond_r"] for x in rs])
                fe = mean_std([x["factor_rel_err"] for x in rs])
                df = mean_std([x["factor"]["acc"] - x["dense"]["acc"] for x in rs])
                dsv = mean_std([x["svd"]["acc"] - x["dense"]["acc"] for x in rs])
                dl = mean_std([x["svd"]["loss"] - x["dense"]["loss"] for x in rs])
                print(f"  {cond:12s} energy>r {e[0]:.4f}+-{e[1]:.4f}  factor_err {fe[0]:.4f}+-{fe[1]:.4f}  "
                      f"factor-dense acc {df[0]:+.4f}+-{df[1]:.4f}  svd-dense acc {dsv[0]:+.4f}+-{dsv[1]:.4f}  "
                      f"svd-dense loss {dl[0]:+.4f}+-{dl[1]:.4f}", flush=True)
            task_res[split] = {"single": single, "pairs": rows}
            with open(os.path.join(args.out, "lowrank.json"), "w") as fh:
                json.dump(results | {task: task_res}, fh, indent=1)
        set_delta(clip, W0, None)
        results[task] = task_res

    with open(os.path.join(args.out, "lowrank.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "lowrank.json"), flush=True)


if __name__ == "__main__":
    main()
