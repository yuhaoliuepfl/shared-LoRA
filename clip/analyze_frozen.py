"""
analyze_frozen.py -- Experiment 6: trainable shared A under LoRA+ vs frozen shared A (FFA-LoRA style),
on the same 8 disjoint RESISC45 shards.

Pools (one adapter per shard, data-order seed 1, A drawn with seed 0 for every adapter in both pools):
  loraplus   A trainable, lr_A = 1e-5, lr_B = 1e-4          a0_d1_s{k}of8                  (from exp1-shards)
  frozen     A frozen at its initialization, lr_B chosen     a0_d1_s{k}of8_frozenA_lrb{lr}  (this notebook)
             on a validation hold-out of shard 0

For each pool: accuracy of every single-shard adapter, and of the merged adapter for S = 2, 4 (up to
--max_subsets subsets) and S = 8, with the dense average, the factor average and rank-r SVD.
For the frozen pool the factor average is exactly the dense average (A is identical), which is checked.

Pre-registered decision (fixed before the run):
  primary split: test.  d_single = mean single acc (loraplus) - mean single acc (frozen)
                        d_merged = S=8 factor-average acc (loraplus) - S=8 factor-average acc (frozen)
  SUPPORTS "trainable A (LoRA+) beats frozen A":        d_single > 0.5 points AND d_merged > 0.5 points
  DOES NOT SUPPORT:                                      otherwise
  impulse_noise is reported as a secondary split and does not enter the decision.

Requires analyze_functional.py, analyze_mechanism.py, analyze_lowrank.py and analyze_scaling.py.

Usage:
  python analyze_frozen.py --runs <dirs> --lrb 3e-4 --out /kaggle/working/analysis_frozen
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

THRESHOLD = 0.5  # percentage points, fixed before the run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lrb", required=True, help="lr_B of the frozen pool, as written in the run tag (e.g. 3e-4)")
    ap.add_argument("--task", default="resisc45")
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--max_subsets", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=["test", "impulse_noise"])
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
    pools = {"loraplus": [f"a0_d1_s{k}of{n}" for k in range(n)],
             "frozen":   [f"a0_d1_s{k}of{n}_frozenA_lrb{args.lrb}" for k in range(n)]}
    tags = [t for pool in pools.values() for t in pool]
    raw = {t: load_adapter(find(args.runs, f"{task}_{t}.pt")) for t in tags}
    deltas = {t: raw[t][0] for t in tags}
    names = list(deltas[tags[0]].keys())

    # sanity checks: same A initialization in both pools; frozen A never moved
    a_init = raw[pools["loraplus"][0]][1]["A_init"]
    for t in tags:
        d = max((raw[t][1]["A_init"][nm] - a_init[nm]).abs().max().item() for nm in names)
        assert d == 0.0, f"{t}: A_init differs from the loraplus pool by {d}"
    for t in pools["frozen"]:
        d = max((raw[t][1]["A"][nm] - raw[t][1]["A_init"][nm]).abs().max().item() for nm in names)
        assert d == 0.0, f"{t}: frozen A moved by {d}"
    drift = {t: sum(((raw[t][1]["A"][nm] - raw[t][1]["A_init"][nm]).norm() / raw[t][1]["A_init"][nm].norm()).item()
                    for nm in names) / len(names) for t in pools["loraplus"]}
    print("checks passed: identical A_init in both pools; frozen A unchanged", flush=True)
    print(f"loraplus pool, ||A - A0|| / ||A0|| (mean over matrices): "
          f"{min(drift.values()):.4f} .. {max(drift.values()):.4f}", flush=True)

    W0 = {nm: clip.get_submodule(nm).weight.detach().clone() for nm in names}
    text_emb = torch.load(find(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
    ds = load_dataset(HF_IDS[task])

    results = {"lrb_frozen": args.lrb, "a_drift_loraplus": drift}
    for split in args.splits:
        loader = DataLoader(HFImages(ds[split], tf), batch_size=256, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        single = {}
        for t in tags:
            set_delta(clip, W0, deltas[t])
            L, y = logits_of(clip, loader, text_emb, device)
            single[t] = metrics(L, y)
        rows = []
        print(f"===== {task}/{split}", flush=True)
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
                    print(f"  {cond:9s} S={S} energy>r {diag['energy_beyond_r']:.4f}  "
                          f"factor_err {diag['factor_rel_err']:.4f} | single {sm:.4f}  "
                          f"dense {ev['dense']['acc']:.4f}  factor {ev['factor']['acc']:.4f}  "
                          f"svd {ev['svd']['acc']:.4f}", flush=True)
        set_delta(clip, W0, None)
        results[split] = {"single": single, "rows": rows}
        with open(os.path.join(args.out, "frozen.json"), "w") as fh:
            json.dump(results, fh, indent=1)

        print(f"\n----- {task}/{split} summary (mean +- std over subsets; accuracies in %)", flush=True)
        print(f"  {'cond':9s} {'S':>2s} {'n':>2s} {'factor_err':>15s} {'single':>13s} {'dense':>13s} "
              f"{'factor':>13s} {'svd':>13s}", flush=True)
        for cond in pools:
            for S in args.sizes:
                rs = [x for x in rows if x["cond"] == cond and x["S"] == S]
                f = lambda v, k=100: mean_std([k * x for x in v])
                fe = f([x["factor_rel_err"] for x in rs], 1)
                cols = [f([x["single_mean_acc"] for x in rs])] + [f([x[k]["acc"] for x in rs])
                                                                for k in ("dense", "factor", "svd")]
                print(f"  {cond:9s} {S:2d} {len(rs):2d} {fe[0]:7.4f}+-{fe[1]:.4f} " +
                      " ".join(f"{c[0]:6.2f}+-{c[1]:.2f}" for c in cols), flush=True)

        s_lp = 100 * sum(single[t]["acc"] for t in pools["loraplus"]) / n
        s_fz = 100 * sum(single[t]["acc"] for t in pools["frozen"]) / n
        m8 = {c: 100 * next(x for x in rows if x["cond"] == c and x["S"] == n)["factor"]["acc"] for c in pools}
        d_single, d_merged = s_lp - s_fz, m8["loraplus"] - m8["frozen"]
        results[split]["decision_inputs"] = {"single_loraplus": s_lp, "single_frozen": s_fz,
                                             "merged8_loraplus": m8["loraplus"], "merged8_frozen": m8["frozen"],
                                             "d_single": d_single, "d_merged": d_merged}
        print(f"\n  [{split}] mean single: loraplus {s_lp:.2f}  frozen {s_fz:.2f}  -> d_single {d_single:+.2f}",
              flush=True)
        print(f"  [{split}] S={n} merged: loraplus {m8['loraplus']:.2f}  frozen {m8['frozen']:.2f}"
              f"  -> d_merged {d_merged:+.2f}", flush=True)
        if split == "test":
            verdict = d_single > THRESHOLD and d_merged > THRESHOLD
            results["verdict"] = "SUPPORTS" if verdict else "DOES NOT SUPPORT"
            print(f"  PRE-REGISTERED DECISION (test, threshold {THRESHOLD} points on both): "
                  f"{results['verdict']} 'trainable A (LoRA+) beats frozen A'", flush=True)
        print(flush=True)
        with open(os.path.join(args.out, "frozen.json"), "w") as fh:
            json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "frozen.json"), flush=True)


if __name__ == "__main__":
    main()
