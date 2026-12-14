"""
analyze_functional.py -- do two same-task LoRA adapters disagree in their weights, in their function, or both?

For each task and each pair of adapters (shared A / independent / only A differs) it measures:

  Weight level (no data):
    fro_cos        Frobenius cosine of the two updates, per weight matrix, averaged over the 48 matrices
    out_overlap    mean principal cosine between the column spaces of B (the output subspaces, r = 16)
    A drift        for each adapter: relative change of A, and principal cosines between row(A) and row(A_init)

  Data-weighted level (input statistics of real test images collected on the base model):
    func_cos       tr(D1 C D2^T) / sqrt(tr(D1 C D1^T) tr(D2 C D2^T)), C = E[x x^T] of the layer input:
                   the cosine between the two layers' output changes D x, pooled over real inputs
    diff share     split each pair into agree = (D1 + D2) / 2 and diff = (D1 - D2) / 2 and report the share of
                   the difference part in weight norm and in output energy on real inputs
    top-k energy   fraction of each part's weight norm that lies in the top-k eigendirections of C

  Function level (full test set):
    accuracy / loss of the base model, each single adapter, the plain average (= agree part),
    the difference part alone, the average rescaled by lambda in {0.5, 0.75, 1.25, 1.5}, and the
    norm-matched average (each layer rescaled to the mean norm of the two endpoint updates);
    prediction agreement and image-embedding cosine between the two adapters of the pair.

Usage:
  python analyze_functional.py --runs /kaggle/working/runs --out /kaggle/working/analysis
"""
import argparse, json, os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel

MODEL_ID = "openai/clip-vit-base-patch32"
HF_IDS = {"eurosat": "tanganke/eurosat", "resisc45": "tanganke/resisc45",
          "cars": "tanganke/stanford_cars", "dtd": "tanganke/dtd", "sun397": "tanganke/sun397"}
PAIRS = {"shared": ("a0_d1", "a0_d2"), "independent": ("a1_d1", "a2_d2"), "only_A": ("a1_d1", "a2_d1")}
LAMBDAS = [0.5, 0.75, 1.25, 1.5]
TOPK = 32
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class HFImages(Dataset):
    def __init__(self, hf_split, tf):
        self.ds, self.tf = hf_split, tf
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        ex = self.ds[i]
        return self.tf(ex["image"].convert("RGB")), ex["label"]


def load_adapter(path):
    d = torch.load(path, map_location="cpu")
    s = d["scaling"]
    delta = {n: s * (d["B"][n] @ d["A"][n]) for n in d["A"]}
    return delta, d


def set_delta(clip, W0, delta):
    with torch.no_grad():
        for n, w0 in W0.items():
            w = clip.get_submodule(n).weight
            w.copy_(w0 if delta is None else w0 + delta[n].to(w0.device, w0.dtype))


def image_features(clip, x):
    return clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)


@torch.no_grad()
def evaluate(clip, loader, text_emb, device):
    clip.eval()
    scale = clip.logit_scale.exp()
    preds, embs, n, correct, loss_sum = [], [], 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            f = image_features(clip, x)
        f = F.normalize(f.float(), dim=-1)
        logits = scale * f @ text_emb.T
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        p = logits.argmax(-1)
        correct += (p == y).sum().item()
        n += y.numel()
        preds.append(p.cpu()); embs.append(f.cpu())
    return {"acc": correct / n, "loss": loss_sum / n}, torch.cat(preds), torch.cat(embs)


@torch.no_grad()
def input_moments(clip, loader, names, device):
    """C_l = E[x x^T] of the input to every adapted matrix, on the base model, over all image tokens."""
    C = {n: None for n in names}
    cnt = {n: 0 for n in names}
    hooks = []
    def make(n):
        def hook(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            C[n] = x.T @ x if C[n] is None else C[n] + x.T @ x
            cnt[n] += x.shape[0]
        return hook
    for n in names:
        hooks.append(clip.get_submodule(n).register_forward_hook(make(n)))
    clip.eval()
    for x, _ in loader:
        clip.vision_model(pixel_values=x.to(device))
    for h in hooks:
        h.remove()
    return {n: (C[n] / cnt[n]).float().cpu() for n in names}


def orth(M):
    q, _ = torch.linalg.qr(M.double())
    return q


def pcos(M1, M2):
    """principal cosines between the column spaces of M1 and M2"""
    return torch.linalg.svdvals(orth(M1).T @ orth(M2)).clamp(max=1.0)


def wnorm2(D):
    return (D.double() ** 2).sum().item()


def onorm2(D, C):
    """output energy on real inputs: tr(D C D^T)"""
    Dd = D.double()
    return ((Dd @ C.double()) * Dd).sum().item()


def weight_stats(d1, d2, a1, a2, C, U):
    fro, func, ov = [], [], []
    w_share, o_share, topk_agree, topk_diff = [], [], [], []
    for n in d1:
        D1, D2, Cn = d1[n], d2[n], C[n]
        fro.append(F.cosine_similarity(D1.flatten(), D2.flatten(), dim=0).item())
        cross = ((D1.double() @ Cn.double()) * D2.double()).sum().item()
        func.append(cross / (onorm2(D1, Cn) * onorm2(D2, Cn)) ** 0.5)
        ov.append(pcos(a1["B"][n], a2["B"][n]).mean().item())
        agree, diff = (D1 + D2) / 2, (D1 - D2) / 2
        w_share.append(wnorm2(diff) / (wnorm2(agree) + wnorm2(diff)))
        o_share.append(onorm2(diff, Cn) / (onorm2(agree, Cn) + onorm2(diff, Cn)))
        Uk = U[n][:, :TOPK].double()
        topk_agree.append(wnorm2(agree.double() @ Uk) / wnorm2(agree))
        topk_diff.append(wnorm2(diff.double() @ Uk) / wnorm2(diff))
    mean = lambda v: sum(v) / len(v)
    return {"fro_cos": mean(fro), "func_cos": mean(func), "out_overlap": mean(ov),
            "diff_weight_share": mean(w_share), "diff_output_share": mean(o_share),
            f"top{TOPK}_energy_agree": mean(topk_agree), f"top{TOPK}_energy_diff": mean(topk_diff)}


def drift(ad):
    rel, pmean, pmin = [], [], []
    for n in ad["A"]:
        A, A0 = ad["A"][n].double(), ad["A_init"][n].double()
        rel.append(((A - A0).norm() / A0.norm()).item())
        c = pcos(A.T, A0.T)
        pmean.append(c.mean().item()); pmin.append(c.min().item())
    mean = lambda v: sum(v) / len(v)
    return {"A_rel_change": mean(rel), "A_rowspace_pcos_mean": mean(pmean), "A_rowspace_pcos_min": mean(pmin)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["eurosat", "resisc45"])
    ap.add_argument("--n_moment", type=int, default=1024, help="test images used to estimate C")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])

    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)
    results = {}
    for task in args.tasks:
        print(f"===== {task}", flush=True)
        test = HFImages(load_dataset(HF_IDS[task], split="test"), tf)
        test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)
        # the test split is sorted by class, so C is estimated on a random subset that covers all classes
        idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:args.n_moment].tolist()
        mom_loader = DataLoader(Subset(test, idx), batch_size=128, num_workers=args.workers)
        text_emb = torch.load(os.path.join(args.runs, f"{task}_text_emb.pt"))["text_emb"].to(device)

        tags = sorted({t for p in PAIRS.values() for t in p})
        adapters = {t: load_adapter(os.path.join(args.runs, f"{task}_{t}.pt")) for t in tags}
        names = list(adapters[tags[0]][0].keys())
        W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}

        set_delta(clip, W0, None)
        C = input_moments(clip, mom_loader, names, device)
        U = {n: torch.linalg.eigh(C[n].double())[1].flip(-1) for n in names}  # eigenvectors, largest first
        base, _, _ = evaluate(clip, test_loader, text_emb, device)
        print(f"base (zero-shot)  acc {base['acc']:.4f}  loss {base['loss']:.4f}", flush=True)

        single, preds, embs = {}, {}, {}
        for t in tags:
            set_delta(clip, W0, adapters[t][0])
            single[t], preds[t], embs[t] = evaluate(clip, test_loader, text_emb, device)
            print(f"single {t}  acc {single[t]['acc']:.4f}  loss {single[t]['loss']:.4f}", flush=True)

        task_res = {"base": base, "single": single, "drift": {t: drift(adapters[t][1]) for t in tags}, "pairs": {}}
        for pname, (t1, t2) in PAIRS.items():
            d1, d2 = adapters[t1][0], adapters[t2][0]
            r = weight_stats(d1, d2, adapters[t1][1], adapters[t2][1], C, U)
            r["pred_agreement"] = (preds[t1] == preds[t2]).float().mean().item()
            r["embed_cos"] = (embs[t1] * embs[t2]).sum(-1).mean().item()
            avg = {n: (d1[n] + d2[n]) / 2 for n in names}
            diff = {n: (d1[n] - d2[n]) / 2 for n in names}
            evals = {}
            for label, delta in [("average", avg), ("diff_only", diff)]:
                set_delta(clip, W0, delta)
                evals[label] = evaluate(clip, test_loader, text_emb, device)[0]
            for lam in LAMBDAS:
                set_delta(clip, W0, {n: lam * avg[n] for n in names})
                evals[f"average_x{lam}"] = evaluate(clip, test_loader, text_emb, device)[0]
            nm = {n: avg[n] * (0.5 * (d1[n].norm() + d2[n].norm()) / avg[n].norm().clamp_min(1e-12)) for n in names}
            set_delta(clip, W0, nm)
            evals["norm_matched"] = evaluate(clip, test_loader, text_emb, device)[0]
            r["evals"] = evals
            r["endpoint_loss_mean"] = 0.5 * (single[t1]["loss"] + single[t2]["loss"])
            task_res["pairs"][pname] = r
            print(f"--- {pname} ({t1} vs {t2})", flush=True)
            for k in ["fro_cos", "func_cos", "out_overlap", "diff_weight_share", "diff_output_share",
                      f"top{TOPK}_energy_agree", f"top{TOPK}_energy_diff", "pred_agreement", "embed_cos"]:
                print(f"  {k:24s} {r[k]:.4f}", flush=True)
            for k, v in evals.items():
                print(f"  {k:24s} acc {v['acc']:.4f}  loss {v['loss']:.4f}  "
                      f"(vs endpoints {v['loss'] - r['endpoint_loss_mean']:+.4f})", flush=True)
        set_delta(clip, W0, None)
        results[task] = task_res

    with open(os.path.join(args.out, "functional_analysis.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "functional_analysis.json"), flush=True)


if __name__ == "__main__":
    main()
