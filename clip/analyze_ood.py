"""
analyze_ood.py -- does the disagreement that two same-task adapters keep in their weights show up when the
input distribution shifts?

For every evaluation split of each task (the clean test split and the corrupted copies shipped with the
dataset: contrast, gaussian_noise, impulse_noise, jpeg_compression, motion_blur, pixelate, spatter) it
re-estimates the input statistics of every adapted layer on that split and reports, for each pair of
adapters (shared A / independent / only A differs):

  func_cos      data-weighted cosine of the two layers' output changes, averaged over the 48 matrices
  pred_agree    fraction of images on which the two adapters predict the same class
  embed_cos     mean cosine between the two adapters' image embeddings
  single acc    accuracy of each adapter
  average       accuracy and loss of the plain average of the two updates, relative to the two adapters

Requires analyze_functional.py in the same directory (shared helpers).

Usage:
  python analyze_ood.py --runs <dir with the trained adapters> --out /kaggle/working/analysis_ood
"""
import argparse, json, os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import (MODEL_ID, HF_IDS, PAIRS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter,
                                set_delta, evaluate, input_moments, onorm2)


def func_cos(d1, d2, C):
    vals = []
    for n in d1:
        D1, D2, Cn = d1[n].double(), d2[n].double(), C[n].double()
        cross = ((D1 @ Cn) * D2).sum().item()
        vals.append(cross / (onorm2(d1[n], C[n]) * onorm2(d2[n], C[n])) ** 0.5)
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--splits", nargs="+", default=None, help="default: every split except train")
    ap.add_argument("--n_moment", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)

    results = {}
    for task in args.tasks:
        ds = load_dataset(HF_IDS[task])
        splits = args.splits or ["test"] + sorted(s for s in ds if s not in ("train", "test"))
        print(f"===== {task}: splits {splits}", flush=True)
        text_emb = torch.load(os.path.join(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
        tags = sorted({t for p in PAIRS.values() for t in p})
        adapters = {t: load_adapter(os.path.join(args.runs, f"{task}_{t}.pt"))[0] for t in tags}
        names = list(adapters[tags[0]].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}

        task_res = {}
        for split in splits:
            data = HFImages(ds[split], tf)
            loader = DataLoader(data, batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)
            idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:args.n_moment].tolist()
            mom_loader = DataLoader(Subset(data, idx), batch_size=128, num_workers=args.workers)

            set_delta(clip, W0, None)
            C = input_moments(clip, mom_loader, names, device)
            base, _, _ = evaluate(clip, loader, text_emb, device)
            single, preds, embs = {}, {}, {}
            for t in tags:
                set_delta(clip, W0, adapters[t])
                single[t], preds[t], embs[t] = evaluate(clip, loader, text_emb, device)

            split_res = {"base": base, "single": single, "pairs": {}}
            print(f"[{task}/{split}]  base acc {base['acc']:.4f}", flush=True)
            for pname, (t1, t2) in PAIRS.items():
                d1, d2 = adapters[t1], adapters[t2]
                set_delta(clip, W0, {n: (d1[n] + d2[n]) / 2 for n in names})
                avg = evaluate(clip, loader, text_emb, device)[0]
                r = {
                    "func_cos": func_cos(d1, d2, C),
                    "pred_agree": (preds[t1] == preds[t2]).float().mean().item(),
                    "embed_cos": (embs[t1] * embs[t2]).sum(-1).mean().item(),
                    "single_acc": [single[t1]["acc"], single[t2]["acc"]],
                    "average": avg,
                    "avg_minus_singles_acc": avg["acc"] - 0.5 * (single[t1]["acc"] + single[t2]["acc"]),
                    "avg_minus_singles_loss": avg["loss"] - 0.5 * (single[t1]["loss"] + single[t2]["loss"]),
                }
                split_res["pairs"][pname] = r
                print(f"  {pname:12s} func_cos {r['func_cos']:.4f}  pred_agree {r['pred_agree']:.4f}  "
                      f"embed_cos {r['embed_cos']:.4f}  single {r['single_acc'][0]:.4f}/{r['single_acc'][1]:.4f}  "
                      f"avg {avg['acc']:.4f}  d_acc {r['avg_minus_singles_acc']:+.4f}  "
                      f"d_loss {r['avg_minus_singles_loss']:+.4f}", flush=True)
            task_res[split] = split_res
            with open(os.path.join(args.out, "ood_analysis.json"), "w") as fh:   # save after every split
                json.dump(results | {task: task_res}, fh, indent=1)
        set_delta(clip, W0, None)
        results[task] = task_res

        print(f"\n----- {task} summary: func_cos (shared / independent / only_A)", flush=True)
        for split in splits:
            p = task_res[split]["pairs"]
            print(f"  {split:18s} {p['shared']['func_cos']:.4f} / {p['independent']['func_cos']:.4f} / "
                  f"{p['only_A']['func_cos']:.4f}   pred_agree {p['shared']['pred_agree']:.4f} / "
                  f"{p['independent']['pred_agree']:.4f} / {p['only_A']['pred_agree']:.4f}", flush=True)

    with open(os.path.join(args.out, "ood_analysis.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "ood_analysis.json"), flush=True)


if __name__ == "__main__":
    main()
