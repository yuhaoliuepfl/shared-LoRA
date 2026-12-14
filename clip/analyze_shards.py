"""
analyze_shards.py -- Experiment 1: merging adapters that were trained on disjoint shards of the training set.

Pools (one adapter per shard, data-order seed 1 for all):
  shared       one draw of A (seed --shared_seed) for every shard     a{shared}_d1_s{k}of{n}
  independent  a different draw of A for every shard                  a{indep0 + k}_d1_s{k}of{n}
For S in --sizes and up to --max_subsets subsets of shards, compares dense average, factor average and
truncated SVD (rank r), reports energy beyond rank r and the factor-average error, and the accuracy of the
merges against the single-shard adapters and against an adapter trained on the full training set
(--reference, optional, same A draw as the shared pool).

Requires analyze_functional.py, analyze_mechanism.py, analyze_lowrank.py and analyze_scaling.py.

Usage:
  python analyze_shards.py --runs <dirs> --out /kaggle/working/analysis_shards --task resisc45
"""
import argparse, json, os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta
from analyze_mechanism import logits_of, metrics
from analyze_lowrank import find, mean_std
from analyze_scaling import build_merges, subsets


def try_find(dirs, fname):
    try:
        return find(dirs, fname)
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="resisc45")
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--shared_seed", type=int, default=0)
    ap.add_argument("--indep_seed0", type=int, default=101)
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--max_subsets", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=["test", "impulse_noise"])
    ap.add_argument("--reference", default="a0_d1", help="full-data adapter with the shared A draw")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)

    n, task = args.n_shards, args.task
    pools = {"shared": [f"a{args.shared_seed}_d1_s{k}of{n}" for k in range(n)],
             "independent": [f"a{args.indep_seed0 + k}_d1_s{k}of{n}" for k in range(n)]}
    tags = [t for pool in pools.values() for t in pool]
    raw = {t: load_adapter(find(args.runs, f"{task}_{t}.pt")) for t in tags}
    deltas = {t: raw[t][0] for t in tags}
    ref_path = try_find(args.runs, f"{task}_{args.reference}.pt")
    ref = load_adapter(ref_path)[0] if ref_path else None
    print(f"reference full-data adapter: {ref_path or 'not found'}", flush=True)
    names = list(deltas[tags[0]].keys())
    W0 = {n_: clip.get_submodule(n_).weight.detach().clone() for n_ in names}
    text_emb = torch.load(find(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
    ds = load_dataset(HF_IDS[task])

    results = {}
    for split in args.splits:
        loader = DataLoader(HFImages(ds[split], tf), batch_size=256, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        single = {}
        for t in tags:
            set_delta(clip, W0, deltas[t])
            L, y = logits_of(clip, loader, text_emb, device)
            single[t] = metrics(L, y)
        ref_m = None
        if ref is not None:
            set_delta(clip, W0, ref)
            L, y = logits_of(clip, loader, text_emb, device)
            ref_m = metrics(L, y)
        rows = []
        ref_txt = "-" if ref_m is None else f"{ref_m['acc']:.4f}"
        print(f"===== {task}/{split}  full-data reference acc {ref_txt}", flush=True)
        for cond, pool in pools.items():
            for S in args.sizes:
                for members in subsets(pool, S, args.max_subsets, 0):
                    merges, diag = build_merges(raw, deltas, list(members), names)
                    ev = {}
                    for kind, delta in merges.items():
                        set_delta(clip, W0, delta)
                        L, y = logits_of(clip, loader, text_emb, device)
                        m = metrics(L, y)
                        ev[kind] = {"acc": m["acc"], "loss": m["loss"]}
                    sm = sum(single[t]["acc"] for t in members) / S
                    rows.append({"cond": cond, "S": S, "members": list(members), **diag,
                                 "single_mean_acc": sm, **ev})
                    print(f"  {cond:12s} S={S} energy>r {diag['energy_beyond_r']:.4f}  "
                          f"factor_err {diag['factor_rel_err']:.4f} | single {sm:.4f}  "
                          f"dense {ev['dense']['acc']:.4f}  factor {ev['factor']['acc']:.4f}  "
                          f"svd {ev['svd']['acc']:.4f}", flush=True)
        results[split] = {"single": single, "reference": ref_m, "rows": rows}
        with open(os.path.join(args.out, "shards.json"), "w") as fh:
            json.dump(results, fh, indent=1)

        print(f"\n----- {task}/{split} summary (mean +- std over subsets; accuracies in %)", flush=True)
        if ref_m is not None:
            print(f"  full-data adapter: {100 * ref_m['acc']:.2f}", flush=True)
        print(f"  {'cond':12s} {'S':>2s} {'n':>2s} {'energy>r':>15s} {'factor_err':>15s} {'single':>13s} "
              f"{'dense':>13s} {'factor':>13s} {'svd':>13s}", flush=True)
        for cond in pools:
            for S in args.sizes:
                rs = [x for x in rows if x["cond"] == cond and x["S"] == S]
                f = lambda v, k=100: mean_std([k * x for x in v])
                e, fe = f([x["energy_beyond_r"] for x in rs], 1), f([x["factor_rel_err"] for x in rs], 1)
                cols = [f([x["single_mean_acc"] for x in rs])] + [f([x[k]["acc"] for x in rs])
                                                                for k in ("dense", "factor", "svd")]
                print(f"  {cond:12s} {S:2d} {len(rs):2d} {e[0]:7.4f}+-{e[1]:.4f} {fe[0]:7.4f}+-{fe[1]:.4f} " +
                      " ".join(f"{c[0]:6.2f}+-{c[1]:.2f}" for c in cols), flush=True)
        print(flush=True)
    print("saved", os.path.join(args.out, "shards.json"), flush=True)


if __name__ == "__main__":
    main()
