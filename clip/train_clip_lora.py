"""
train_clip_lora.py -- LoRA fine-tuning of the CLIP ViT-B/32 image encoder with a zero-shot text head.

Configuration (identical for every CLIP adapter):
  2000 steps, AdamW, batch 128, no weight decay, linear warm-up over 200 steps then cosine decay to 0,
  rank 16, alpha 32 (alpha/r = 2), no LoRA dropout, LoRA applied to q/k/v/out projections of all
  12 vision blocks (48 matrices), LoRA+ learning rates (1e-5 for A, 1e-4 for B).

Two seeds are kept separate on purpose:
  --a_seed     sets ONLY the initialization of the LoRA A matrices (B always starts at zero)
  --data_seed  sets the order in which training images are visited
so that "shared A" (same a_seed, different data_seed), "independent" (both differ) and
"only A differs" (different a_seed, same data_seed) can be produced exactly.

Usage (Kaggle / Colab):
  pip install -q peft datasets
  python train_clip_lora.py --task eurosat --a_seed 0 --data_seed 1 --out runs
  python train_clip_lora.py --task eurosat --a_seed 0 --data_seed 1 --out runs --smoke   # 20-step check

Added for Experiment 6 (frozen-A control, FFA-LoRA style):
  --freeze_a        keep A at its initialization (not trained, not in the optimizer); only B is trained
  --val_frac f      hold out a fraction f of the (shard's) training images as a validation set; the
                    run then reports validation accuracy instead of test accuracy (used only to choose lr_B)
  Both options add a suffix to the run tag (_frozenA_lrb<lr_b>, _val<f>) so that no existing file is overwritten.
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from datasets import load_dataset
from transformers import CLIPModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model

MODEL_ID = "openai/clip-vit-base-patch32"
DATASETS = {  # verified on the Hugging Face hub: fields "image" and "label"
    "eurosat":  ("tanganke/eurosat",  "a centered satellite photo of {}."),
    "resisc45": ("tanganke/resisc45", "satellite imagery of {}."),
    "cars":     ("tanganke/stanford_cars", "a photo of a {}, a type of car."),
    "dtd":      ("tanganke/dtd", "a photo of a {} texture."),
    "sun397":   ("tanganke/sun397", "a photo of a {}."),
    # added for Experiment 7 (the 8-task benchmark of Ilharco et al.; templates follow their CLIP templates)
    "gtsrb":    ("tanganke/gtsrb", 'a zoomed in photo of a "{}" traffic sign.'),
    "mnist":    ("ylecun/mnist", 'a photo of the number: "{}".'),
    "svhn":     ("ufldl-stanford/svhn:cropped_digits", 'a photo of the number: "{}".'),
}


def load_task_dataset(hf_id):
    """hf_id may carry a config after a colon, e.g. "ufldl-stanford/svhn:cropped_digits"."""
    name, _, config = hf_id.partition(":")
    return load_dataset(name, config) if config else load_dataset(name)


def class_names(ds):
    feat = ds["train"].features["label"]
    names = getattr(feat, "names", None)
    return list(names) if names else [str(i) for i in range(feat.num_classes)]
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TARGET = r".*vision_model\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"


class HFImages(Dataset):
    def __init__(self, hf_split, tf):
        self.ds, self.tf = hf_split, tf
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        ex = self.ds[i]
        return self.tf(ex["image"].convert("RGB")), ex["label"]


def lora_modules(model):
    """All LoRA-wrapped layers, in a fixed (sorted) order, as {name: module}."""
    found = {n: m for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})}
    return dict(sorted(found.items()))


def init_A(model, a_seed):
    """Kaiming-uniform A (bound 1/sqrt(fan_in), PEFT's default) drawn from a generator seeded only by a_seed."""
    g = torch.Generator().manual_seed(a_seed)
    A0 = {}
    with torch.no_grad():
        for name, m in lora_modules(model).items():
            W = m.lora_A["default"].weight            # shape (r, d_in)
            bound = 1.0 / math.sqrt(W.shape[1])
            new = (torch.rand(W.shape, generator=g) * 2 - 1) * bound
            W.copy_(new.to(W.device, W.dtype))
            m.lora_B["default"].weight.zero_()
            A0[name] = new.clone()
    return A0


def lr_lambda(step, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def evaluate(clip, loader, text_emb, device, max_n=None):
    clip.eval()
    n = correct = 0
    loss_sum = 0.0
    scale = clip.logit_scale.exp()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            f = F.normalize(clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output).float(), dim=-1)
        logits = scale * f @ text_emb.T
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        n += y.numel()
        if max_n and n >= max_n:
            break
    clip.train()
    return correct / n, loss_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=DATASETS, required=True)
    ap.add_argument("--a_seed", type=int, required=True)
    ap.add_argument("--data_seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr_a", type=float, default=1e-5)
    ap.add_argument("--lr_b", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n_shards", type=int, default=1, help="split the training set into this many disjoint shards")
    ap.add_argument("--shard", type=int, default=0, help="which shard to train on (0-based)")
    ap.add_argument("--shard_seed", type=int, default=0, help="seed of the permutation that defines the shards")
    ap.add_argument("--smoke", action="store_true", help="20 steps, evaluate on 256 test images")
    ap.add_argument("--freeze_a", action="store_true", help="keep A frozen at its initialization")
    ap.add_argument("--val_frac", type=float, default=0.0, help="hold out this fraction of training images")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.warmup = 20, 5

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.data_seed)          # any remaining randomness follows the data seed
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.task}_a{args.a_seed}_d{args.data_seed}"
    if args.n_shards > 1:
        assert 0 <= args.shard < args.n_shards
        tag += f"_s{args.shard}of{args.n_shards}"
    if args.freeze_a:
        tag += f"_frozenA_lrb{args.lr_b:g}"
    elif (args.lr_a, args.lr_b) != (1e-5, 1e-4):   # non-default LoRA+ rates get their own tag (Experiment 7d)
        tag += f"_lra{args.lr_a:g}_lrb{args.lr_b:g}"
    if args.val_frac > 0:
        tag += f"_val{args.val_frac:g}"

    hf_id, template = DATASETS[args.task]
    ds = load_task_dataset(hf_id)
    classnames = class_names(ds)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    gen = torch.Generator().manual_seed(args.data_seed)
    train_set = HFImages(ds["train"], tf)
    if args.n_shards > 1:
        perm = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(args.shard_seed))
        train_set = Subset(train_set, perm[args.shard::args.n_shards].tolist())
    val_set = None
    if args.val_frac > 0:
        idx = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(12345)).tolist()
        n_val = int(round(args.val_frac * len(train_set)))
        val_set = Subset(train_set, idx[:n_val])
        train_set = Subset(train_set, idx[n_val:])
        print(f"[{tag}] validation hold-out: {len(val_set)} images, training on {len(train_set)}", flush=True)
        print(f"[{tag}] shard {args.shard}/{args.n_shards}: {len(train_set)} training images", flush=True)
    train_loader = DataLoader(train_set, batch_size=args.bs, shuffle=True, drop_last=True,
                              generator=gen, num_workers=args.workers, pin_memory=True, persistent_workers=True)
    eval_set = val_set if val_set is not None else HFImages(ds["test"], tf)
    test_loader = DataLoader(eval_set, batch_size=256, shuffle=False,
                             num_workers=args.workers, pin_memory=True)

    print(f"[{tag}] {len(classnames)} classes, {len(ds['train'])} train / {len(ds['test'])} test images", flush=True)
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device)
    tok = CLIPTokenizer.from_pretrained(MODEL_ID)
    with torch.no_grad():
        t = tok([template.format(c) for c in classnames], padding=True, return_tensors="pt").to(device)
        text_emb = F.normalize(clip.text_projection(clip.text_model(**t).pooler_output).float(), dim=-1)

    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none", target_modules=TARGET)
    model = get_peft_model(clip, cfg)          # LoRA layers are injected into `clip` in place
    n_lora = len(lora_modules(clip))
    assert n_lora == 48, f"expected 48 adapted matrices, found {n_lora}"
    A0 = init_A(clip, args.a_seed)

    if args.freeze_a:
        for n_, p_ in clip.named_parameters():
            if "lora_A" in n_:
                p_.requires_grad_(False)
    pa = [p for n, p in clip.named_parameters() if p.requires_grad and "lora_A" in n]
    pb = [p for n, p in clip.named_parameters() if p.requires_grad and "lora_B" in n]
    if args.freeze_a:
        assert len(pa) == 0 and len(pb) == 48 and sum(p.requires_grad for p in clip.parameters()) == 48
        opt = torch.optim.AdamW([{"params": pb, "lr": args.lr_b}], weight_decay=0.0)
    else:
        assert len(pa) == len(pb) == 48 and sum(p.requires_grad for p in clip.parameters()) == 96
        opt = torch.optim.AdamW([{"params": pa, "lr": args.lr_a}, {"params": pb, "lr": args.lr_b}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.warmup, args.steps))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scale = clip.logit_scale.exp().detach()

    clip.train()
    step, t0, it = 0, time.time(), iter(train_loader)
    while step < args.steps:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            f = F.normalize(clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output).float(), dim=-1)
        loss = F.cross_entropy(scale * f @ text_emb.T, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 100 == 0 or step == args.steps:
            print(f"[{tag}] step {step}/{args.steps}  loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)

    acc, tloss = evaluate(clip, test_loader, text_emb, device, max_n=256 if args.smoke else None)
    if args.freeze_a:   # A must be bit-identical to its initialization
        drift = max((m.lora_A["default"].weight.detach().float().cpu() - A0[n]).abs().max().item()
                    for n, m in lora_modules(clip).items())
        assert drift == 0.0, f"frozen A moved: max |A - A0| = {drift}"
    split_name = "val" if val_set is not None else "test"
    print(f"[{tag}] evaluated on {split_name}", flush=True)
    print(f"[{tag}] test acc {acc:.4f}  test loss {tloss:.4f}", flush=True)

    mods = lora_modules(clip)
    out = {
        "A": {n: m.lora_A["default"].weight.detach().float().cpu() for n, m in mods.items()},
        "B": {n: m.lora_B["default"].weight.detach().float().cpu() for n, m in mods.items()},
        "A_init": A0,
        "scaling": args.alpha / args.rank,      # Delta W = scaling * B @ A
        "test_acc": acc, "test_loss": tloss,
        "config": vars(args) | {"model": MODEL_ID, "dataset": hf_id, "template": template,
                                "eval_split": "val" if val_set is not None else "test"},
    }
    torch.save(out, os.path.join(args.out, f"{tag}.pt"))
    torch.save({"text_emb": text_emb.cpu(), "classnames": classnames, "template": template},
               os.path.join(args.out, f"{args.task}_text_emb.pt"))
    with open(os.path.join(args.out, f"{tag}.json"), "w") as fh:
        json.dump({"test_acc": acc, "test_loss": tloss, **out["config"]}, fh, indent=1)
    print(f"[{tag}] saved", flush=True)


if __name__ == "__main__":
    main()
