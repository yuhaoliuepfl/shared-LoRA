"""exp10_run.py -- Experiment 10c (training) and 10d (extraction, generation, concept accuracy); one worker per GPU.

Fixed before any run of 10c/10d:
  concepts      red, blue (color) and cube, sphere (shape)
  adapters      per concept, 3 batches b = 0, 1, 2; for each batch one adapter with the shared initialization of A
                (a_seed 0, the same draw for every adapter of Experiment 10) and one with its own draw
                (a_seed 1000 * (manifest index + 1) + 101 + b); the two adapters of a batch see the same images in the
                same order with the same noise (data_seed b): only the initialization of A differs
  training      sd_lora.train, 1000 steps (pilot 10b rule), final checkpoint only
  extraction    on the full updates dW_k = s B_k A_k (k = 1, 2, 3) of the three adapters of one arm:
                a position (i, j) of an adapted matrix agrees when the three dW_k[i, j] are nonzero and of one sign;
                agreeing positions are ranked by rel = std_k / |mean_k| (population std) over all 64 matrices together;
                for f < 1 the top f * (number of positions) are kept with the value mean_k dW_k[i, j], all others are
                zero; if fewer positions agree, all agreeing ones are kept; f = 1 is the plain average of all positions
  fractions f   0.01 0.02 0.05 0.10 0.20 0.33 0.50 1.00, the same for both arms
  evaluation    200 images per configuration, seeds 0..199 for every configuration; concept accuracy = fraction of
                images whose classified color (red/blue concepts) or shape (cube/sphere concepts) is the concept
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sd_lora

CONCEPTS = {"red": ("color", "red"), "blue": ("color", "blue"), "cube": ("shape", "cube"), "sphere": ("shape", "sphere")}
MANIFEST_INDEX = {"red": 0, "cube": 1, "metal": 2, "blue": 3, "sphere": 4}
BATCHES = [0, 1, 2]
STEPS = 1000
SHARED_A_SEED = 0
FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.33, 0.50, 1.00]
N_IMAGES = 200


def a_seed(concept, arm, b):
    return SHARED_A_SEED if arm == "s" else 1000 * (MANIFEST_INDEX[concept] + 1) + 101 + b


def name(concept, arm, b):
    return f"{concept}_{arm}_b{b}"


def train_jobs():
    return [dict(concept=c, arm=arm, batch=b) for c in CONCEPTS for b in BATCHES for arm in ("s", "i")]


def gen_jobs(concepts):
    jobs = []
    for c in concepts:
        for arm in ("s", "i"):
            jobs += [dict(concept=c, kind="single", arm=arm, batch=b) for b in BATCHES]
            jobs += [dict(concept=c, kind="extract", arm=arm, f=f) for f in FRACTIONS]
    return jobs


def job_id(j):
    if "f" in j:
        return f"{j['concept']}_{j['arm']}_f{j['f']:.2f}"
    if j.get("kind") == "single":
        return f"{j['concept']}_{j['arm']}_b{j['batch']}_single"
    return name(j["concept"], j["arm"], j["batch"])


def load_rows(input_root):
    """All renders listed by every manifest.json under input_root, with absolute paths."""
    import glob
    rows = {}
    for m in sorted(glob.glob(os.path.join(input_root, "**", "manifest.json"), recursive=True)):
        for r in json.load(open(m)):
            rows[r["file"]] = dict(r, path=os.path.join(os.path.dirname(m), r["file"]))
    return list(rows.values())


def extract(ckpts, f):
    """Element-wise extraction from three adapters (see module docstring). Returns (delta, stats)."""
    deltas = [sd_lora.delta_from_ckpt(p) for p in ckpts]
    names = sorted(deltas[0])
    total = sum(deltas[0][n].numel() for n in names)
    full_energy = sum((sum(d[n] for d in deltas) / 3).pow(2).sum().item() for n in names)
    if f >= 1.0:
        return {n: sum(d[n] for d in deltas) / 3 for n in names}, \
               {"kept_frac": 1.0, "energy_frac": 1.0, "agree_frac": None, "threshold": None}

    def stats(n):
        X = torch.stack([d[n] for d in deltas])
        mean = X.mean(0)
        rel = X.std(0, unbiased=False) / mean.abs().clamp_min(1e-30)
        agree = ((X > 0).all(0) | (X < 0).all(0))
        return mean, rel, agree

    rels = []
    for n in names:
        _, rel, agree = stats(n)
        rels.append(rel[agree].flatten())
    allrel = torch.cat(rels)
    k = int(round(f * total))
    thr = float("inf") if k >= allrel.numel() else torch.kthvalue(allrel, max(k, 1)).values.item()
    out, kept, e_kept = {}, 0, 0.0
    for n in names:
        mean, rel, agree = stats(n)
        mask = agree & (rel <= thr)
        out[n] = mean * mask
        kept += int(mask.sum())
        e_kept += out[n].pow(2).sum().item()
    return out, {"kept_frac": kept / total, "energy_frac": e_kept / full_energy, "agree_frac": allrel.numel() / total,
                 "threshold": thr}


def run_train(jobs, args):
    rows = load_rows(args.input)
    for j in jobs:
        out_dir = os.path.join(args.out, "ckpt", name(j["concept"], j["arm"], j["batch"]))
        if os.path.exists(os.path.join(out_dir, f"step{STEPS:05d}.pt")):
            print(f"JOB {job_id(j)} exists, skipped", flush=True)
            continue
        paths = [r["path"] for r in rows if r["split"] == f"{j['concept']}_b{j['batch']}"]
        assert len(paths) == 36, (j, len(paths))
        t0 = time.time()
        drift = sd_lora.train(paths, args.class_dir, out_dir, a_seed=a_seed(j["concept"], j["arm"], j["batch"]),
                              steps=STEPS, ckpt_every=0, data_seed=j["batch"], device=args.device, tag=job_id(j))
        json.dump({"job": j, "a_seed": a_seed(j["concept"], j["arm"], j["batch"]), "data_seed": j["batch"],
                   "drift_A": drift, "seconds": time.time() - t0}, open(os.path.join(out_dir, "train.json"), "w"))
        print(f"JOB {job_id(j)} trained, drift of A {drift:.4f} ({time.time() - t0:.0f}s)", flush=True)


def run_gen(jobs, args):
    from PIL import Image
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "grids"), exist_ok=True)
    clf = sd_lora.AttributeClassifier(device=args.device)
    gen = sd_lora.Generator(device=args.device)
    seeds = list(range(args.n_images))
    ck = lambda c, arm, b: os.path.join(args.ckpt_root, name(c, arm, b), f"step{STEPS:05d}.pt")
    for j in jobs:
        res_path = os.path.join(args.out, "results", job_id(j) + ".json")
        if os.path.exists(res_path):
            print(f"JOB {job_id(j)} exists, skipped", flush=True)
            continue
        t0 = time.time()
        c, arm = j["concept"], j["arm"]
        if j["kind"] == "single":
            delta, st = sd_lora.delta_from_ckpt(ck(c, arm, j["batch"])), {}
        else:
            delta, st = extract([ck(c, arm, b) for b in BATCHES], j["f"])
        imgs = gen.generate(delta, seeds)
        pred = clf.predict(imgs)
        attr, value = CONCEPTS[c]
        acc = sum(p == value for p in pred[attr]) / len(seeds)
        g = Image.new("RGB", (8 * 128, 128))
        for i, im in enumerate(imgs[:8]):
            g.paste(im.resize((128, 128)), (i * 128, 0))
        g.save(os.path.join(args.out, "grids", job_id(j) + ".png"))
        json.dump({"job": j, "concept_accuracy": acc, "n": len(seeds), "stats": st,
                   "pred_color": pred["color"], "pred_shape": pred["shape"], "seconds": time.time() - t0},
                  open(res_path, "w"))
        print(f"JOB {job_id(j)} concept accuracy {100 * acc:.1f}%  {st}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "gen"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    ap.add_argument("--concepts", nargs="+", default=list(CONCEPTS))
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--class_dir")
    ap.add_argument("--ckpt_root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    # test-only overrides (tiny random models on CPU); never set on Kaggle
    ap.add_argument("--test_model"); ap.add_argument("--test_clf"); ap.add_argument("--test_n_adapted", type=int)
    ap.add_argument("--test_img_size", type=int); ap.add_argument("--test_steps", type=int)
    args = ap.parse_args()
    if args.test_steps:
        STEPS = args.test_steps
    if args.test_model:
        sd_lora.MODEL, sd_lora.N_ADAPTED = args.test_model, args.test_n_adapted
        sd_lora.Images.__init__.__defaults__ = (args.test_img_size,)
        _clf = sd_lora.AttributeClassifier.__init__
        sd_lora.AttributeClassifier.__init__ = lambda self, device="cuda": _clf(self, device, args.test_clf)
    if args.mode == "train":
        jobs = train_jobs()[args.worker::args.n_workers]
        print(f"worker {args.worker}: {len(jobs)} training jobs", flush=True)
        run_train(jobs, args)
    else:
        jobs = gen_jobs(args.concepts)[args.worker::args.n_workers]
        print(f"worker {args.worker}: {len(jobs)} generation jobs", flush=True)
        run_gen(jobs, args)
    print(f"DONE worker {args.worker}", flush=True)
