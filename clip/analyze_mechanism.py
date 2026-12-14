"""
analyze_mechanism.py -- why does the plain average of two independently initialized adapters help under
distribution shift? Four measurements, each tied to one candidate mechanism (following Wortsman et al.,
"Robust Fine-Tuning of Zero-Shot Models", CVPR 2022, Section 5).

For every split (clean test + corrupted copies) and every pair of adapters (shared / independent / only_A):

  1. Output ensemble vs weight average
       oens  = average of the two adapters' logits          (pure ensemble, no interaction between layers)
       wavg  = model whose update is the average of the two updates
     wavg ~ oens  -> the gain is an ensemble effect
     wavg > oens  -> something beyond ensembling (loss-landscape effect)

  2. Prediction diversity (WiSE-FT definition)
       fraction of images on which the two adapters disagree AND one of them is correct
     no diversity -> nothing for averaging to gain

  3. Override analysis and confidence
       margin = largest minus second-largest logit of each adapter
       on images where the two adapters disagree: which one does the merged model follow,
       and how often is the followed one the more confident adapter
     high follow-the-confident rate -> averaging works by deferring to the more certain model

  4. Norm-matched scaling control
       each single adapter scaled by rho = ||average update|| / mean ||single update|| of that pair,
       i.e. a model with exactly the norm of the average but no second adapter mixed in; also scaled by 0.5
     scaled single ~ wavg  -> the gain comes from the smaller update (moving towards zero-shot CLIP)
     scaled single ~ single and wavg better -> the gain comes from mixing the two adapters

Requires analyze_functional.py in the same directory.

Usage:
  python analyze_mechanism.py --runs <dir with trained adapters> --out /kaggle/working/analysis_mech
"""
import argparse, json, os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, PAIRS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta


@torch.no_grad()
def logits_of(clip, loader, text_emb, device):
    clip.eval()
    scale = clip.logit_scale.exp()
    out, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            f = clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)
        f = F.normalize(f.float(), dim=-1)
        out.append((scale * f @ text_emb.T).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def metrics(L, y):
    top2 = L.topk(2, dim=-1).values
    return {"acc": (L.argmax(-1) == y).float().mean().item(),
            "loss": F.cross_entropy(L, y).item(),
            "margin": (top2[:, 0] - top2[:, 1]).mean().item()}


def margin_per_sample(L):
    top2 = L.topk(2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def override(L1, L2, Lm):
    """on images where adapters 1 and 2 disagree: whom does the merged model follow, and is it the more confident one"""
    p1, p2, pm = L1.argmax(-1), L2.argmax(-1), Lm.argmax(-1)
    dis = p1 != p2
    n_dis = int(dis.sum())
    if n_dis == 0:
        return {"n_disagree": 0, "follow_1": 0.0, "follow_2": 0.0, "follow_neither": 0.0, "follow_more_confident": None}
    f1, f2 = dis & (pm == p1), dis & (pm == p2)
    m1, m2 = margin_per_sample(L1), margin_per_sample(L2)
    followed = f1 | f2
    conf_ok = (f1 & (m1 >= m2)) | (f2 & (m2 > m1))
    return {"n_disagree": n_dis,
            "follow_1": f1.sum().item() / n_dis, "follow_2": f2.sum().item() / n_dis,
            "follow_neither": (dis & ~followed).sum().item() / n_dis,
            "follow_more_confident": (conf_ok.sum().item() / followed.sum().item()) if followed.any() else None}


def global_norm(delta):
    return sum((d.double() ** 2).sum() for d in delta.values()).sqrt().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--splits", nargs="+", default=None, help="default: every split except train")
    ap.add_argument("--fixed_scale", type=float, default=0.5)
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
        text_emb = torch.load(os.path.join(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)
        tags = sorted({t for p in PAIRS.values() for t in p})
        adapters = {t: load_adapter(os.path.join(args.runs, f"{task}_{t}.pt"))[0] for t in tags}
        names = list(adapters[tags[0]].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}
        avgs = {p: {n: (adapters[a][n] + adapters[b][n]) / 2 for n in names} for p, (a, b) in PAIRS.items()}
        rho = {p: global_norm(avgs[p]) / (0.5 * (global_norm(adapters[a]) + global_norm(adapters[b])))
               for p, (a, b) in PAIRS.items()}
        print(f"===== {task}  norm ratio of the average: " +
              "  ".join(f"{p} {r:.4f}" for p, r in rho.items()), flush=True)

        task_res = {"rho": rho}
        for split in splits:
            loader = DataLoader(HFImages(ds[split], tf), batch_size=256, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
            L, y = {}, None
            set_delta(clip, W0, None)
            L["base"], y = logits_of(clip, loader, text_emb, device)
            for t in tags:
                set_delta(clip, W0, adapters[t])
                L[t], _ = logits_of(clip, loader, text_emb, device)

            split_res = {"base": metrics(L["base"], y), "single": {t: metrics(L[t], y) for t in tags}, "pairs": {}}
            print(f"[{task}/{split}]  base acc {split_res['base']['acc']:.4f}", flush=True)
            for p, (a, b) in PAIRS.items():
                set_delta(clip, W0, avgs[p])
                Lw, _ = logits_of(clip, loader, text_emb, device)
                Lo = (L[a] + L[b]) / 2
                scaled = {}
                for s_name, s in [("rho", rho[p]), ("fixed", args.fixed_scale)]:
                    ms = []
                    for t in (a, b):
                        set_delta(clip, W0, {n: s * adapters[t][n] for n in names})
                        ms.append(metrics(logits_of(clip, loader, text_emb, device)[0], y))
                    scaled[s_name] = {k: 0.5 * (ms[0][k] + ms[1][k]) for k in ms[0]} | {"scale": s}
                p1, p2 = L[a].argmax(-1), L[b].argmax(-1)
                single_mean = {k: 0.5 * (split_res["single"][a][k] + split_res["single"][b][k]) for k in ("acc", "loss", "margin")}
                r = {
                    "single_mean": single_mean,
                    "weight_avg": metrics(Lw, y),
                    "output_ens": metrics(Lo, y),
                    "scaled_rho": scaled["rho"],
                    "scaled_fixed": scaled["fixed"],
                    "disagree": (p1 != p2).float().mean().item(),
                    "diversity": ((p1 != p2) & ((p1 == y) | (p2 == y))).float().mean().item(),
                    "override_weight_avg": override(L[a], L[b], Lw),
                    "override_output_ens": override(L[a], L[b], Lo),
                }
                split_res["pairs"][p] = r
                fc_w = r["override_weight_avg"]["follow_more_confident"]
                fc_o = r["override_output_ens"]["follow_more_confident"]
                print(f"  {p:12s} single {single_mean['acc']:.4f}/{single_mean['loss']:.4f}  "
                      f"wavg {r['weight_avg']['acc']:.4f}/{r['weight_avg']['loss']:.4f}  "
                      f"oens {r['output_ens']['acc']:.4f}/{r['output_ens']['loss']:.4f}  "
                      f"x{rho[p]:.2f} {scaled['rho']['acc']:.4f}/{scaled['rho']['loss']:.4f}  "
                      f"x{args.fixed_scale} {scaled['fixed']['acc']:.4f}/{scaled['fixed']['loss']:.4f}  "
                      f"div {r['diversity']:.4f}  disagree {r['disagree']:.4f}  "
                      f"follow-confident w {'-' if fc_w is None else f'{fc_w:.3f}'} "
                      f"o {'-' if fc_o is None else f'{fc_o:.3f}'}", flush=True)
            task_res[split] = split_res
            with open(os.path.join(args.out, "mechanism_analysis.json"), "w") as fh:   # save after every split
                json.dump(results | {task: task_res}, fh, indent=1)
        set_delta(clip, W0, None)
        results[task] = task_res

        print(f"\n----- {task} summary, independent pair: change relative to the mean of the two adapters "
              f"(acc / loss)", flush=True)
        print(f"  {'split':18s} {'weight avg':>18s} {'output ens':>18s} {'scaled x rho':>18s} "
              f"{'scaled x fixed':>18s} {'diversity':>10s}", flush=True)
        for split in splits:
            r = task_res[split]["pairs"]["independent"]
            sm = r["single_mean"]
            d = lambda m: f"{m['acc'] - sm['acc']:+.4f}/{m['loss'] - sm['loss']:+.4f}"
            print(f"  {split:18s} {d(r['weight_avg']):>18s} {d(r['output_ens']):>18s} "
                  f"{d(r['scaled_rho']):>18s} {d(r['scaled_fixed']):>18s} {r['diversity']:>10.4f}", flush=True)

    with open(os.path.join(args.out, "mechanism_analysis.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "mechanism_analysis.json"), flush=True)


if __name__ == "__main__":
    main()
