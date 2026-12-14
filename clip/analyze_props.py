"""
analyze_props.py -- Experiments 2-5 (no training).

  cross   Experiment 2. Adapters for different tasks that share the initial A: is the factor average still the
          exact average? Merges of an EuroSAT and a RESISC45 adapter, evaluated on both tasks.
  order   Experiment 3. Shared A: does the factor average give the same result for every grouping and order?
          Independent A: does chaining rank-r truncations lose more than one truncation, and depend on order?
  cost    Experiment 4. Wall-clock time and extra GPU memory of factor average, dense average and
          factor-route truncated SVD, for S adapters on d x d matrices (shapes only, random factors).
  deploy  Experiment 5. File sizes of the merged results, GPU memory to hold K merged models, time to switch
          between merged models, and throughput with the update folded into the weights vs kept as an adapter.

Requires analyze_functional.py, analyze_mechanism.py, analyze_lowrank.py and analyze_scaling.py.

Usage:
  python analyze_props.py --runs <dirs> --out /kaggle/working/analysis_props [--sections cross order cost deploy]
"""
import argparse, copy, json, os, random, statistics, time, traceback
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel
from analyze_functional import MODEL_ID, HF_IDS, CLIP_MEAN, CLIP_STD, HFImages, load_adapter, set_delta
from analyze_mechanism import logits_of, metrics
from analyze_lowrank import find, mean_std
from analyze_scaling import build_merges

TASKS = ["eurosat", "resisc45"]
OOD = {"eurosat": "contrast", "resisc45": "impulse_noise"}
SHARED6 = [f"a0_d{i}" for i in range(1, 7)]
INDEP6 = ["a1_d1", "a2_d2", "a3_d3", "a4_d4", "a5_d5", "a6_d6"]


class Ctx:
    pass


def loader_for(ctx, task, split):
    key = (task, split)
    if key not in ctx.loaders:
        if task not in ctx.ds:
            ctx.ds[task] = load_dataset(HF_IDS[task])
        ctx.loaders[key] = DataLoader(HFImages(ctx.ds[task][split], ctx.tf), batch_size=256, shuffle=False,
                                      num_workers=ctx.workers, pin_memory=True)
    return ctx.loaders[key]


def text_emb(ctx, task):
    if task not in ctx.temb:
        ctx.temb[task] = torch.load(find(ctx.runs, f"{task}_text_emb.pt"))["text_emb"].to(ctx.device)
    return ctx.temb[task]


def acc_of(ctx, delta, task, split):
    set_delta(ctx.clip, ctx.W0, delta)
    L, y = logits_of(ctx.clip, loader_for(ctx, task, split), text_emb(ctx, task), ctx.device)
    m = metrics(L, y)
    return {"acc": m["acc"], "loss": m["loss"]}


def raw_of(ctx, task, tag):
    return load_adapter(find(ctx.runs, f"{task}_{tag}.pt"))


def factors(raw_entry, names, dtype=torch.float64):
    """{name: (B_scaled, A)} with Delta W = B_scaled @ A"""
    s = raw_entry["scaling"]
    return {n: ((s * raw_entry["B"][n]).to(dtype), raw_entry["A"][n].to(dtype)) for n in names}


def weighted_trunc(pairs, weights, r):
    """best rank-r approximation of sum_i w_i B_i A_i from the factors only; returns (B', A')"""
    U = torch.cat([w * B for (B, _), w in zip(pairs, weights)], dim=1)
    V = torch.cat([A for _, A in pairs], dim=0).T
    Qu, Ru = torch.linalg.qr(U)
    Qv, Rv = torch.linalg.qr(V)
    Ut, sig, Vt = torch.linalg.svd(Ru @ Rv.T)
    sq = sig[:r].sqrt()
    return Qu @ (Ut[:, :r] * sq), (sq[:, None] * Vt[:r]) @ Qv.T


def rel(x, y):
    return ((x - y).norm() / y.norm()).item()


# ------------------------------------------------------------------ Experiment 2
def exp_cross(ctx):
    out = {}
    names = ctx.names
    pairs = {"shared": [("eurosat", "a0_d1"), ("resisc45", "a0_d1")],
             "independent": [("eurosat", "a1_d1"), ("resisc45", "a2_d2")]}
    for cond, ((t1, g1), (t2, g2)) in pairs.items():
        r1, r2 = raw_of(ctx, t1, g1), raw_of(ctx, t2, g2)
        a_init_diff = max((r1[1]["A_init"][n] - r2[1]["A_init"][n]).abs().max().item() for n in names)
        merges, diag = build_merges({"E": r1, "R": r2}, {"E": r1[0], "R": r2[0]}, ["E", "R"], names)
        models = {"eurosat adapter": r1[0], "resisc45 adapter": r2[0], **merges}
        table = {m: {t: acc_of(ctx, d, t, "test")["acc"] for t in TASKS} for m, d in models.items()}
        out[cond] = {"pair": [f"{t1}_{g1}", f"{t2}_{g2}"], "max_initial_A_difference": a_init_diff, **diag,
                     "acc": table}
        print(f"\n[cross] {cond}: {t1}_{g1} + {t2}_{g2}   max |A_init difference| {a_init_diff:.2e}  "
              f"energy>r {diag['energy_beyond_r']:.4f}  factor_err {diag['factor_rel_err']:.4f}", flush=True)
        print(f"  {'model':18s} {'eurosat acc':>12s} {'resisc45 acc':>13s}", flush=True)
        for m, row in table.items():
            print(f"  {m:18s} {100 * row['eurosat']:12.2f} {100 * row['resisc45']:13.2f}", flush=True)
    return out


# ------------------------------------------------------------------ Experiment 3
def exp_order(ctx, n_orders=5):
    out = {}
    names, r = ctx.names, ctx.rank
    for task in TASKS:
        res = {}
        # shared: grouping and order of the factor average
        F = [factors(raw_of(ctx, task, t)[1], names, torch.float32) for t in SHARED6]
        mean = lambda xs, ws=None: sum((w if ws else 1 / len(xs)) * x for x, w in zip(xs, ws or [None] * len(xs)))
        devs = {"tree (1,2)(3,4)(5,6)": [], "tree (1,2,3)(4,5)(6)": [], "running mean, random order": []}
        rng = random.Random(0)
        order = list(range(6)); rng.shuffle(order)
        one_shot, running = {}, {}
        for n in names:
            Bs, As = [f[n][0] for f in F], [f[n][1] for f in F]
            P0 = mean(Bs) @ mean(As)
            one_shot[n] = P0
            g = lambda idx: (mean([Bs[i] for i in idx]), mean([As[i] for i in idx]))
            t1 = [g([0, 1]), g([2, 3]), g([4, 5])]
            P1 = mean([b for b, _ in t1]) @ mean([a for _, a in t1])
            t2 = [g([0, 1, 2]), g([3, 4]), g([5])]
            w2 = [3 / 6, 2 / 6, 1 / 6]
            P2 = mean([b for b, _ in t2], w2) @ mean([a for _, a in t2], w2)
            Bm, Am = Bs[order[0]].clone(), As[order[0]].clone()
            for k, i in enumerate(order[1:], start=2):
                Bm += (Bs[i] - Bm) / k
                Am += (As[i] - Am) / k
            P3 = Bm @ Am
            running[n] = P3
            for key, P in zip(devs, (P1, P2, P3)):
                devs[key].append(rel(P, P0))
        acc_one = acc_of(ctx, one_shot, task, "test")["acc"]
        acc_run = acc_of(ctx, running, task, "test")["acc"]
        res["shared"] = {"max_rel_difference_to_one_shot": {k: max(v) for k, v in devs.items()},
                         "acc_one_shot": acc_one, "acc_running_mean": acc_run}
        print(f"\n[order] {task} shared (6 adapters, float32): largest relative difference to the one-shot average",
              flush=True)
        for k, v in devs.items():
            print(f"  {k:30s} {max(v):.2e}", flush=True)
        print(f"  accuracy one-shot {100 * acc_one:.2f}   running mean {100 * acc_run:.2f}", flush=True)

        # independent: one truncation vs chained truncations
        G = [factors(raw_of(ctx, task, t)[1], names) for t in INDEP6]
        dense = {n: sum(g[n][0] @ g[n][1] for g in G) / 6 for n in names}

        def chain_sequential(order_):
            M = {}
            for n in names:
                B, A = G[order_[0]][n]
                for k, i in enumerate(order_[1:], start=2):
                    B, A = weighted_trunc([(B, A), G[i][n]], [(k - 1) / k, 1 / k], r)
                M[n] = B @ A
            return M

        def chain_tree():
            M = {}
            for n in names:
                lv = [weighted_trunc([G[i][n], G[j][n]], [0.5, 0.5], r) for i, j in ((0, 1), (2, 3), (4, 5))]
                B, A = weighted_trunc(lv, [1 / 3] * 3, r)
                M[n] = B @ A
            return M

        one = {}
        for n in names:
            B, A = weighted_trunc([g[n] for g in G], [1 / 6] * 6, r)
            one[n] = B @ A
        variants = {"dense (rank 96, exact)": dense, "one truncation": one, "tree of truncations": chain_tree()}
        orders = []
        for k in range(n_orders):
            o = list(range(6)); random.Random(100 + k).shuffle(o); orders.append(o)
            variants[f"sequential order {k + 1}"] = chain_sequential(o)
        rows = {}
        for name, M in variants.items():
            err = sum(rel(M[n], dense[n]) for n in names) / len(names)
            accs = {sp: acc_of(ctx, {n: M[n].float() for n in names}, task, sp)["acc"] for sp in ("test", OOD[task])}
            rows[name] = {"rel_error_to_dense": err, **accs}
        seq = [rows[f"sequential order {k + 1}"] for k in range(n_orders)]
        res["independent"] = {"rows": rows, "orders": orders}
        print(f"[order] {task} independent (6 adapters): relative error to the dense average, accuracy (%)",
              flush=True)
        print(f"  {'merge':26s} {'rel err':>8s} {'test':>7s} {OOD[task]:>16s}", flush=True)
        for name, v in rows.items():
            print(f"  {name:26s} {v['rel_error_to_dense']:8.4f} {100 * v['test']:7.2f} {100 * v[OOD[task]]:16.2f}",
                  flush=True)
        for key in ("rel_error_to_dense", "test", OOD[task]):
            m, s = mean_std([x[key] for x in seq])
            k = 1 if key == "rel_error_to_dense" else 100
            print(f"  sequential orders, {key:18s} {k * m:.4f} +- {k * s:.4f}", flush=True)
        out[task] = res
    return out


# ------------------------------------------------------------------ Experiment 4
def time_it(fn, device, max_reps=3):
    def run():
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0
    run()                                    # warm-up
    first = run()
    times = [first] + ([run() for _ in range(max_reps - 1)] if first < 2.0 else [])
    return statistics.median(times)


def exp_cost(ctx, r=16):
    out = []
    Ss = [2, 4, 8, 16, 32, 64, 128, 256]
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    print("\n[cost] per d x d matrix; multiply by the number of adapted matrices (48 for CLIP ViT-B/32, "
          "128 for a 32-layer decoder with q/k/v/o)", flush=True)
    print(f"  {'device':6s} {'d':>5s} {'S':>4s} {'factor ms':>11s} {'dense ms':>11s} {'svd ms':>11s} "
          f"{'factor MiB':>11s} {'dense MiB':>11s} {'svd MiB':>11s}", flush=True)
    for device in devices:
        for d in (768, 4096):
            for S in Ss:
                if device == "cpu" and d == 4096 and S > 64:
                    continue
                g = torch.Generator(device="cpu").manual_seed(S)
                Bs = [torch.randn(d, r, generator=g).to(device) for _ in range(S)]
                As = [torch.randn(r, d, generator=g).to(device) / d ** 0.5 for _ in range(S)]

                def f_factor():
                    return torch.stack(Bs).mean(0), torch.stack(As).mean(0)

                def f_dense():
                    D = torch.zeros(d, d, device=device)
                    for B, A in zip(Bs, As):
                        D.addmm_(B, A)
                    return D / S

                def f_svd():
                    return weighted_trunc(list(zip(Bs, As)), [1 / S] * S, r)

                row = {"device": device, "d": d, "S": S}
                for name, fn in (("factor", f_factor), ("dense", f_dense), ("svd", f_svd)):
                    row[f"{name}_ms"] = 1000 * time_it(fn, device)
                    if device == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        res = fn()
                        torch.cuda.synchronize()
                        row[f"{name}_mib"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                        del res
                    else:
                        row[f"{name}_mib"] = float("nan")
                out.append(row)
                print(f"  {device:6s} {d:5d} {S:4d} {row['factor_ms']:11.3f} {row['dense_ms']:11.3f} "
                      f"{row['svd_ms']:11.3f} {row['factor_mib']:11.2f} {row['dense_mib']:11.2f} "
                      f"{row['svd_mib']:11.2f}", flush=True)
                del Bs, As
    return out


# ------------------------------------------------------------------ Experiment 5
def exp_deploy(ctx, task="resisc45", Ks=(1, 5, 10, 20)):
    out = {}
    names, dev = ctx.names, ctx.device
    adir = os.path.join(ctx.out, "artifacts")
    os.makedirs(adir, exist_ok=True)
    Fs = [factors(raw_of(ctx, task, t)[1], names, torch.float32) for t in SHARED6]
    Fi = [factors(raw_of(ctx, task, t)[1], names, torch.float32) for t in INDEP6]
    merged = {n: (sum(f[n][0] for f in Fs) / 6, sum(f[n][1] for f in Fs) / 6) for n in names}
    dense = {n: merged[n][0] @ merged[n][1] for n in names}
    concat = {n: (torch.cat([f[n][0] for f in Fi], 1) / 6, torch.cat([f[n][1] for f in Fi], 0)) for n in names}

    files = {
        "shared, factor average (rank 16)": {n: (b.half(), a.half()) for n, (b, a) in merged.items()},
        "independent, exact merge (rank 96)": {n: (b.half(), a.half()) for n, (b, a) in concat.items()},
        "dense update (48 x 768 x 768)": {n: v.half() for n, v in dense.items()},
        "full vision encoder, folded": {k: v.half().cpu() for k, v in ctx.clip.vision_model.state_dict().items()},
    }
    sizes = {}
    print(f"\n[deploy] file sizes, float16 ({task}, merging 6 adapters)", flush=True)
    for name, obj in files.items():
        path = os.path.join(adir, name.split(",")[0].replace(" ", "_") + f"_{len(sizes)}.pt")
        torch.save(obj, path)
        sizes[name] = os.path.getsize(path) / 2 ** 20
        print(f"  {name:38s} {sizes[name]:9.2f} MiB", flush=True)
    out["file_MiB"] = sizes

    mem = {}
    if dev == "cuda":
        print("[deploy] extra GPU memory to hold K different merged models (float16)", flush=True)
        for K in Ks:
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            copies = [copy.deepcopy(ctx.clip.vision_model).half() for _ in range(K)]
            torch.cuda.synchronize()
            folded = (torch.cuda.memory_allocated() - base) / 2 ** 20
            del copies
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            adapters = [{n: (b.half().to(dev), a.half().to(dev)) for n, (b, a) in merged.items()} for _ in range(K)]
            torch.cuda.synchronize()
            ad = (torch.cuda.memory_allocated() - base) / 2 ** 20
            del adapters
            torch.cuda.empty_cache()
            mem[K] = {"K full models, MiB": folded, "one base + K adapters, MiB": ad}
            print(f"  K={K:3d}   K folded models {folded:9.1f} MiB   K adapters on one base {ad:7.1f} MiB",
                  flush=True)
    out["memory_MiB"] = mem

    # switching between merged models
    full_path = [p for p in os.listdir(adir) if p.startswith("full_vision_encoder")][0]
    full_path = os.path.join(adir, full_path)
    ad_path = [p for p in os.listdir(adir) if p.startswith("shared")][0]
    ad_path = os.path.join(adir, ad_path)
    vm = ctx.clip.vision_model

    def switch_full():
        sd = torch.load(full_path, map_location=dev)
        vm.load_state_dict({k: v.float() for k, v in sd.items()})

    def switch_adapter():
        a = torch.load(ad_path, map_location=dev)
        with torch.no_grad():
            for n, (b, aa) in a.items():
                ctx.clip.get_submodule(n).weight.copy_(ctx.W0[n] + (b.float() @ aa.float()))

    sw = {"load folded full model, ms": 1000 * time_it(switch_full, dev),
          "load adapter and fold it in, ms": 1000 * time_it(switch_adapter, dev)}
    out["switch_ms"] = sw
    print("[deploy] time to switch to another merged model (median, file already in page cache)", flush=True)
    for k, v in sw.items():
        print(f"  {k:36s} {v:9.1f}", flush=True)

    # per-request cost: update folded into the weights vs kept as an adapter
    tp = {}
    if dev == "cuda":
        x = torch.randn(128, 3, 224, 224, device=dev)

        def fwd():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ctx.clip.visual_projection(ctx.clip.vision_model(pixel_values=x).pooler_output)

        set_delta(ctx.clip, ctx.W0, {n: dense[n].to(dev) for n in names})
        t_fold = time_it(lambda: [fwd() for _ in range(10)], dev)
        set_delta(ctx.clip, ctx.W0, None)
        hooks = []
        for n, (b, a) in merged.items():
            bh, ah = b.half().to(dev), a.half().to(dev)
            hooks.append(ctx.clip.get_submodule(n).register_forward_hook(
                lambda m, inp, o, bh=bh, ah=ah: o + (inp[0].to(ah.dtype) @ ah.T) @ bh.T))
        t_ad = time_it(lambda: [fwd() for _ in range(10)], dev)
        for h in hooks:
            h.remove()
        tp = {"folded, images/s": 1280 / t_fold, "adapter, images/s": 1280 / t_ad}
        print("[deploy] throughput, batch 128, float16", flush=True)
        print(f"  folded into the weights {tp['folded, images/s']:8.0f} images/s   kept as an adapter "
              f"{tp['adapter, images/s']:8.0f} images/s   ratio {tp['adapter, images/s'] / tp['folded, images/s']:.3f}",
              flush=True)
    out["throughput"] = tp
    set_delta(ctx.clip, ctx.W0, None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", nargs="+", default=["cross", "order", "cost", "deploy"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ctx = Ctx()
    ctx.runs, ctx.out, ctx.workers = args.runs, args.out, args.workers
    ctx.device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", ctx.device, flush=True)
    ctx.tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    ctx.clip = CLIPModel.from_pretrained(MODEL_ID).to(ctx.device)
    ctx.ds, ctx.loaders, ctx.temb = {}, {}, {}
    first = raw_of(ctx, "eurosat", "a0_d1")
    ctx.names = list(first[0].keys())
    ctx.rank = first[1]["A"][ctx.names[0]].shape[0]
    ctx.W0 = {n: ctx.clip.get_submodule(n).weight.detach().clone() for n in ctx.names}

    sections = {"cross": exp_cross, "order": exp_order, "cost": exp_cost, "deploy": exp_deploy}
    results = {}
    for name in args.sections:
        print(f"\n################ {name}", flush=True)
        try:
            results[name] = sections[name](ctx)
        except Exception:
            traceback.print_exc()
            results[name] = {"error": traceback.format_exc()}
        set_delta(ctx.clip, ctx.W0, None)
        with open(os.path.join(args.out, "props.json"), "w") as fh:
            json.dump(results, fh, indent=1, default=str)
    print("saved", os.path.join(args.out, "props.json"), flush=True)


if __name__ == "__main__":
    main()
