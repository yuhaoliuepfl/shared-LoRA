"""
analyze_crosstask_split.py -- Experiment 9: Experiment 7e re-evaluated without selecting on the reported test images.

WHY
  In Experiment 7e, lambda and lr_B were selected on the test sets and the accuracy at the selected point was reported
  on the same test sets. Here every test set is split once, by a fixed seed, into two disjoint halves:
    selection half  -> lambda (and lr_B, for the "best" arm) are chosen here
    report half     -> every accuracy in the paper comes from here
  Nothing is retrained: the 48 adapters of Experiments 7a/7b/7d/7e are reused unchanged.

WHAT IS EVALUATED (identical for every arm)
  conditions  S+_1e-4 S+_1e-3 (shared A, trained)   F_1e-4 F_1e-3 (shared A, frozen)   I+_1e-4 I+_1e-3 (independent A)
  operators   dense / factor / svd, dW = lam * S * s * M   (frozen A: one operator, the three are identical)
  lambda      the grid of Experiment 7
  merges      --part 8task: the 8-task merge        --part pairs: the 4 pairs of Experiment 7
  For every (merge, condition, operator, lambda, task) the correctness of every test image is stored as bits, so the
  selection and the report are computed afterwards on the CPU (--combine), from the same predictions.

REPRODUCTION GATE (in --combine)
  The full-test peak over lambda of every curve must reproduce exp7_combined.json within 0.05 points; otherwise the
  run is rejected before any split result is read.

PRE-REGISTERED DECISIONS (unchanged from Experiment 7e; threshold 0.5 points; evaluated on the report half)
  D1  |S+ factor - F| <= 0.5                               D2  S+ factor - max(I+ factor, I+ svd) > 0.5
  D3  |S+ factor - I+ dense| <= 0.5                        D4  S+ dense - S+ factor > 0.5
  Key claim of the paper (8-task merge, best lr_B): S+ factor - max(I+ factor, I+ svd) > 0.5 on the report half.
"""
import argparse, glob, json, os, sys, time
import numpy as np

TASKS = ["sun397", "cars", "resisc45", "eurosat", "svhn", "gtsrb", "mnist", "dtd"]
PAIRS = [("svhn", "mnist"), ("eurosat", "resisc45"), ("svhn", "eurosat"), ("mnist", "resisc45")]
MERGES = {"8tasks": tuple(TASKS), **{"+".join(p): p for p in PAIRS}}
LAMBDAS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]   # identical to Experiments 7, 7d, 7e
LRS = ["1e-4", "1e-3"]
CONDS = ["S+_1e-4", "S+_1e-3", "F_1e-4", "F_1e-3", "I+_1e-4", "I+_1e-3"]
OPS = ["dense", "factor", "svd"]
THRESHOLD = 0.5
SPLIT_SEED = 0


def ops_for(cond):
    return ["dense"] if cond.startswith("F") else OPS


def fname(cond, task):
    k = TASKS.index(task)
    kind, lr = cond.split("_")
    seed = 0 if kind in ("S+", "F") else 101 + k
    if kind == "F":
        return f"{task}_a0_d1_frozenA_lrb{float(lr):g}.pt"
    return f"{task}_a{seed}_d1" + ("" if lr == "1e-4" else "_lra1e-05_lrb0.001") + ".pt"


def find(dirs, name):
    for d in dirs:
        hits = glob.glob(os.path.join(d, "**", name), recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError(name)


def halves(task, n):
    """Fixed split of a test set: (selection indices, report indices)."""
    perm = np.random.default_rng([SPLIT_SEED, TASKS.index(task)]).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def key(m, c, op, lam, t):
    return f"{m}|{c}|{op}|{lam:g}|{t}"


# ----------------------------------------------------------------------------------------------- evaluation (GPU)
def evaluate(args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import CLIPModel
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_clip_lora import DATASETS, MODEL_ID, CLIP_MEAN, CLIP_STD, load_task_dataset

    device = "cuda"
    merges = ["8tasks"] if args.part == "8task" else list(MERGES)[1:]
    tasks = sorted({t for m in merges for t in MERGES[m]}, key=TASKS.index)
    jobs = [(m, c, op) for m in merges for c in CONDS for op in ops_for(c)]
    print("part", args.part, "| tasks", tasks, "| curves", len(jobs), flush=True)

    raw = {(c, t): torch.load(find(args.runs, fname(c, t)), map_location="cpu") for c in CONDS for t in tasks}
    names = list(raw[CONDS[0], tasks[0]]["A"].keys())
    r = raw[CONDS[0], tasks[0]]["A"][names[0]].shape[0]
    s = raw[CONDS[0], tasks[0]]["scaling"]
    ref = raw["S+_1e-4", tasks[0]]["A_init"]
    for t in tasks:
        for c in CONDS:
            a0 = raw[c, t]["A_init"]
            if c[0] in "SF":
                assert all(torch.equal(a0[n], ref[n]) for n in names), f"{c}/{t}: A_init not the shared draw"
            else:
                assert not torch.equal(a0[names[0]], ref[names[0]]), f"{c}/{t}: independent A_init equals shared"
                for t2 in tasks:
                    if t2 != t:
                        assert not torch.equal(a0[names[0]], raw[c, t2]["A_init"][names[0]]), f"{c}: A_init repeated"
            if c.startswith("F"):
                assert all((raw[c, t]["A"][n].float() - a0[n].float()).abs().max().item() == 0 for n in names), \
                    f"{c}/{t}: frozen A changed"
        assert all(torch.equal(raw["I+_1e-4", t]["A_init"][n], raw["I+_1e-3", t]["A_init"][n]) for n in names)
    print("checks passed: shared A_init for S+ and F; frozen A unchanged; independent A_init distinct per task",
          flush=True)

    # one-time cache of the preprocessed test images (uint8 after resize + center crop; ToTensor and Normalize are
    # applied on the GPU with the same formula, so the network sees the same inputs as in Experiment 7)
    pre = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                              transforms.CenterCrop(224)])

    class Raw(Dataset):
        def __init__(self, split):
            self.ds = split
        def __len__(self):
            return len(self.ds)
        def __getitem__(self, i):
            ex = self.ds[i]
            return np.asarray(pre(ex["image"].convert("RGB")), dtype=np.uint8), ex["label"]

    os.makedirs(args.cache, exist_ok=True)
    X, Y = {}, {}
    t0 = time.time()
    for t in tasks:
        px, py = os.path.join(args.cache, f"{t}_x.npy"), os.path.join(args.cache, f"{t}_y.npy")
        if not (os.path.exists(px) and os.path.exists(py)):
            ds = Raw(load_task_dataset(DATASETS[t][0])["test"])
            xs = np.lib.format.open_memmap(px + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(ds), 224, 224, 3))
            ys = np.empty(len(ds), dtype=np.int64)
            i = 0
            for xb, yb in DataLoader(ds, batch_size=256, shuffle=False, num_workers=args.workers):
                xs[i:i + len(yb)] = xb.numpy()
                ys[i:i + len(yb)] = yb.numpy()
                i += len(yb)
            xs.flush(); del xs
            os.replace(px + ".tmp.npy", px)
            np.save(py, ys)
        X[t], Y[t] = np.load(px, mmap_mode="r"), np.load(py)   # memory-mapped; the page cache keeps it in RAM
        print(f"cached {t}: {len(Y[t])} test images  ({time.time() - t0:.0f}s)", flush=True)

    clip = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    W0 = {n: clip.get_submodule(n).weight.detach().clone() for n in names}
    text = {t: torch.load(find(args.runs, f"{t}_text_emb.pt"))["text_emb"].to(device) for t in tasks}
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def correct(t):
        x, y = X[t], Y[t]
        out = np.empty(len(y), dtype=bool)
        for i in range(0, len(y), args.batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + args.batch])).to(device)
            xb = (xb.permute(0, 3, 1, 2).float().div_(255) - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):   # as in training and in Experiment 7
                f = F.normalize(clip.visual_projection(clip.vision_model(pixel_values=xb).pooler_output).float(), dim=-1)
            out[i:i + args.batch] = (f @ text[t].T).argmax(-1).cpu().numpy() == y[i:i + args.batch]
        return out

    def apply(dw):
        with torch.no_grad():
            for n in names:
                w = clip.get_submodule(n).weight
                w.copy_(W0[n] if dw is None else W0[n] + dw[n].to(w.dtype))

    def merged_M(c, members, op):
        M, err, en = {}, [], []
        for n in names:
            B = [raw[c, t]["B"][n].double().to(device) for t in members]
            A = [raw[c, t]["A"][n].double().to(device) for t in members]
            dense = sum(b @ a for b, a in zip(B, A)) / len(members)
            factor = (sum(B) / len(members)) @ (sum(A) / len(members))
            sv = torch.linalg.svdvals(dense)
            err.append(((factor - dense).norm() / dense.norm()).item())
            en.append(((sv[r:] ** 2).sum() / (sv ** 2).sum()).item())
            if op == "dense":
                M[n] = dense
            elif op == "factor":
                M[n] = factor
            else:
                U, S_, Vh = torch.linalg.svd(dense, full_matrices=False)
                M[n] = (U[:, :r] * S_[:r]) @ Vh[:r]
        return M, {"factor_rel_err": sum(err) / len(names), "energy_beyond_r": sum(en) / len(names)}

    bits, meta = {}, {"part": args.part, "lambdas": LAMBDAS, "split_seed": SPLIT_SEED,
                      "n_test": {t: int(len(Y[t])) for t in tasks}, "diag": {}}
    path_bits = os.path.join(args.out, f"bits_{args.part}.npz")
    path_meta = os.path.join(args.out, f"meta_{args.part}.json")
    os.makedirs(args.out, exist_ok=True)

    def save():
        np.savez_compressed(path_bits, **bits)
        with open(path_meta, "w") as fh:
            json.dump(meta, fh, indent=1)

    for c in CONDS:
        for t in tasks:
            apply({n: s * raw[c, t]["B"][n].double().to(device) @ raw[c, t]["A"][n].double().to(device) for n in names})
            bits[f"single|{c}|{t}"] = np.packbits(correct(t))
        print(f"singles {c} done  ({time.time() - t0:.0f}s)", flush=True)
    save()
    for m, c, op in jobs:
        members = MERGES[m]
        M, diag = merged_M(c, members, op)
        meta["diag"][f"{m}|{c}"] = diag
        full = []
        for lam in LAMBDAS:
            apply({n: lam * len(members) * s * M[n] for n in names})
            accs = []
            for t in members:
                b = correct(t)
                bits[key(m, c, op, lam, t)] = np.packbits(b)
                accs.append(b.mean())
            full.append(sum(accs) / len(accs))
        save()
        i = int(np.argmax(full))
        print(f"[{m}] {c} {op:6s} full-test peak {100 * full[i]:.2f} at lam {LAMBDAS[i]}  "
              f"factor_err {diag['factor_rel_err']:.4f}  energy>r {diag['energy_beyond_r']:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
    apply(None)
    print("saved", path_bits, path_meta, flush=True)


# ----------------------------------------------------------------------------------------------- combine (CPU)
def combine(args):
    bits, n_test, diag = {}, {}, {}
    for p in args.parts:
        z = np.load(p)
        bits.update({k: z[k] for k in z.files})
        meta = json.load(open(p.replace("bits_", "meta_").replace(".npz", ".json")))
        assert meta["lambdas"] == LAMBDAS and meta["split_seed"] == SPLIT_SEED
        n_test.update(meta["n_test"])
        diag.update(meta["diag"])
    H = {t: halves(t, n) for t, n in n_test.items()}
    cache = {}

    def vec(k, t):
        if k not in cache:
            cache[k] = np.unpackbits(bits[k])[: n_test[t]].astype(bool)
        return cache[k]

    def curve_key(m, c, op, lam, t):
        return key(m, c, "dense" if c.startswith("F") else op, lam, t)

    def mean_acc(m, c, op, lam, part):          # part: "full", "sel" or "rep"
        accs = []
        for t in MERGES[m]:
            v = vec(curve_key(m, c, op, lam, t), t)
            accs.append(v.mean() if part == "full" else v[H[t][0 if part == "sel" else 1]].mean())
        return 100 * sum(accs) / len(accs)

    # reproduction gate: full-test peaks must match Experiment 7e
    ref = json.load(open(args.ref))["peak"]
    worst = 0.0
    for m in MERGES:
        for c in CONDS:
            for op in OPS:
                peak = max(mean_acc(m, c, op, lam, "full") for lam in LAMBDAS)
                d = abs(peak - 100 * ref[f"{m}|{c}|{op}"])
                worst = max(worst, d)
                assert d <= 0.05, f"{m}|{c}|{op}: full-test peak {peak:.2f} vs Experiment 7e {100 * ref[f'{m}|{c}|{op}']:.2f}"
    print(f"reproduction gate passed: every full-test peak within {worst:.3f} points of Experiment 7e")

    def P(m, kind, op, lr):
        """Select (lr_B, lambda) on the selection half, report the mean accuracy on the report half."""
        lrs = LRS if lr == "best" else [lr]
        cand = [(mean_acc(m, f"{kind}_{l}", op, lam, "sel"), l, lam) for l in lrs for lam in LAMBDAS]
        _, l, lam = max(cand, key=lambda x: x[0])
        return mean_acc(m, f"{kind}_{l}", op, lam, "rep"), l, lam

    cols = [("S+", "factor"), ("S+", "svd"), ("S+", "dense"), ("F", "dense"), ("I+", "factor"), ("I+", "svd"),
            ("I+", "dense")]
    table = {}
    print("\n===== report half: mean accuracy over member tasks (%), lr_B and lambda selected on the selection half")
    print(f"  {'merge':18s}" + "".join(f"{c + ' ' + op:>20s}" for c, op in cols))
    for m in MERGES:
        row = {f"{c} {op}": P(m, c, op, "best") for c, op in cols}
        table[m] = row
        print(f"  {m:18s}" + "".join(f"{v[0]:7.2f} ({v[1]},{v[2]:g})".rjust(20) for v in row.values()))
    print("\n  matched lr_B (report half):")
    for lr in LRS:
        for m in MERGES:
            print(f"  lr_B={lr} {m:18s}" + "".join(f"{P(m, c, op, lr)[0]:8.2f}" for c, op in cols))

    sm = {}
    for c in CONDS:
        sm[c] = 100 * np.mean([vec(f"single|{c}|{t}", t)[H[t][1]].mean() for t in TASKS if f"single|{c}|{t}" in bits])
    print("\n  mean single-task accuracy, report half: " + "  ".join(f"{c} {v:.2f}" for c, v in sm.items()))

    V = lambda m, c, op, lr: P(m, c, op, lr)[0]
    tests = {
        "D1 S+ factor matches F":            lambda m, lr: abs(V(m, "S+", "factor", lr) - V(m, "F", "dense", lr)) <= THRESHOLD,
        "D2 S+ factor beats best I+ rank-r": lambda m, lr: V(m, "S+", "factor", lr) - max(V(m, "I+", "factor", lr), V(m, "I+", "svd", lr)) > THRESHOLD,
        "D3 S+ factor matches I+ dense":     lambda m, lr: abs(V(m, "S+", "factor", lr) - V(m, "I+", "dense", lr)) <= THRESHOLD,
        "D4 S+ factor loses to S+ dense":    lambda m, lr: V(m, "S+", "dense", lr) - V(m, "S+", "factor", lr) > THRESHOLD,
    }
    result = {}
    print("\n===== PRE-REGISTERED DECISIONS on the report half (8-task merge AND at least 3 of 4 pairs)")
    for name, f in tests.items():
        result[name] = {}
        for lr in ("best", "1e-4", "1e-3"):
            ok8 = bool(f("8tasks", lr))
            npairs = int(sum(f("+".join(p), lr) for p in PAIRS))
            verdict = "YES" if ok8 and npairs >= 3 else "NO"
            result[name][lr] = {"8tasks": ok8, "pairs": npairs, "verdict": verdict}
            print(f"  {name:36s} lr_B={lr:5s}: 8-task {'pass' if ok8 else 'fail'}, pairs {npairs}/4 -> {verdict}"
                  + ("   <- primary" if lr == "best" else ""))
    gap = V("8tasks", "S+", "factor", "best") - max(V("8tasks", "I+", "factor", "best"), V("8tasks", "I+", "svd", "best"))
    print(f"\n===== KEY CLAIM (8 tasks): S+ factor - best I+ rank-r = {gap:+.2f} points on the report half "
          f"-> {'SUPPORTED' if gap > THRESHOLD else 'NOT SUPPORTED'} (threshold {THRESHOLD})")
    with open(args.out, "w") as fh:
        json.dump({"table_report_half": {m: {k: list(v) for k, v in row.items()} for m, row in table.items()},
                   "single_report_half": sm, "decisions": result, "key_gap": gap, "diag": diag,
                   "split_seed": SPLIT_SEED, "reproduction_worst_diff": worst}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["8task", "pairs"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/tmp/exp9_cache")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--parts", nargs="+")
    ap.add_argument("--ref", help="exp7_combined.json of Experiment 7e")
    args = ap.parse_args()
    combine(args) if args.combine else evaluate(args)
