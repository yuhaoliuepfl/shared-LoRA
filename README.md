# Aligning LoRA Adapters at Initialization

Yuhao Liu, Martin Nicolas Everaert, Zhuoqian Yang, Sabine Süsstrunk

Code, Kaggle notebooks and result files for the paper *Aligning LoRA Adapters at Initialization* (preprint in preparation; the arXiv link will be added here).

## Summary

LoRA adapters trained on the same task are often merged into a single adapter. When each adapter starts from its own random initialization of `A`, two adapters trained on the same CLIP task are nearly orthogonal in weight space, with a cosine similarity of 0.03 between their updates, yet they predict the same class for 96–99% of test images. Averaging them costs no accuracy, but the average is no longer low-rank: for eight adapters, 34% of its energy lies beyond the adapter rank.

We share a single random initialization of `A` across adapters. This raises the cosine similarity of their updates to 0.94–0.98 and lets us average `B` and `A` separately. The merged adapter keeps the original rank and matches the accuracy of the dense average to within 0.1 points, without forming the dense update or computing a decomposition. Shared coordinates also make the weights of different adapters comparable position by position: on Stable Diffusion, the weights on which three shared-initialization adapters agree generate the trained concept on their own.

<p align="center"><img src="figures/fig5_factor_merge.png" width="85%"></p>

## Main results

| Setting | Shared `A` | Independent `A` |
|---|---|---|
| Same task: cosine between updates (CLIP) | 0.94–0.98 | 0.03 |
| RESISC45, 8 adapters on disjoint shards, rank-16 merge | 89.1% (factor average) | 87.8% (best rank-16 merge) |
| 8-task benchmark, rank-16 merge, mean accuracy | 69.6% (factor average) | 64.1% (best rank-16 merge); 70.6% full-rank average |
| Stable Diffusion: positions where three adapters change in the same direction | 53% | 25% (rate of unrelated signs) |
| Stable Diffusion: images showing the concept, agreeing weights only | 84.5–95.5% | at most 33% |

Averaging the factors of 256 adapters takes 1.8 ms per 4096×4096 matrix, 118 times faster than a dense average, and the merged CLIP adapter takes 2.3 MiB instead of 54 MiB.

In the cross-task experiments, λ and the learning rate of `B` are selected on one half of each test set and every accuracy is reported on the other half.

<p align="center"><img src="figures/fig9_extraction_samples.png" width="85%"></p>

## Repository layout

```
clip/        LoRA training on the CLIP ViT-B/32 image encoder and all CLIP analyses
sd/          DreamBooth-LoRA on Stable Diffusion 1.5, CLEVR-style rendering, weight extraction
notebooks/   the Kaggle notebooks that produced the results, one folder per experiment
results/     the result files the figures are drawn from
figures/     one script per paper figure
```

## Method in one line

Every adapter draws `A` from the same seed; `B` starts at zero; both factors are trained with LoRA+ learning rates (1e-5 for `A`, 1e-3 or 1e-4 for `B`), so `A` stays close to its shared initialization. The merged adapter is `mean(B) · mean(A)`. In `clip/train_clip_lora.py`, `--a_seed` sets only the initialization of `A` and `--data_seed` only the data order, so shared and independent initializations differ in nothing else.

## Reproducing the experiments

All experiments were run on Kaggle (one or two T4 GPUs). Each notebook writes the scripts it needs with `%%writefile` and states in its first cell which GPU and which outputs of earlier notebooks it needs as Kaggle inputs. The scripts in `clip/` and `sd/` are the same code, collected in one place.

| Paper section | Notebooks |
|---|---|
| Same task: near-orthogonal updates, same predictions | `trainlora`, `trainlora2`, `compareloras`, `analyze-mechanism`, `replication-analysis`, `addnoise` |
| Merging at the original rank, same task | `low-rank-merging`, `merging-s-2-6-adapters`, `test-out-of-distribution-ensemble-gain`, `exp1-shards`, `exp8-shards-allS` |
| Merging cost, storage, merge order | `exp2to5-props` |
| Different tasks (reported numbers) | training: `exp7-crosstask` (7a, 7b, 7d, 7e); evaluation: `exp9-split` |
| Frozen `A` (appendix) | `exp6-frozenA`, `exp7-crosstask` (7c, 7d) |
| Which weights carry a concept (Stable Diffusion) | `exp10-sd` (10a/10a2 render, 10b pilot, 10c train, 10d extraction) |

`exp7-crosstask` 7f–7h evaluate on the full test sets and are kept for completeness; the paper reports the split evaluation of `exp9-split`.

Training a single CLIP adapter:

```bash
pip install -r requirements.txt
python clip/train_clip_lora.py --task eurosat --a_seed 0 --data_seed 1 --out runs            # shared draw of A
python clip/train_clip_lora.py --task eurosat --a_seed 101 --data_seed 1 --out runs          # independent draw
python clip/train_clip_lora.py --task eurosat --a_seed 0 --data_seed 1 --out runs --smoke    # 20-step check
```

The CLEVR-style renders need Blender 2.93 (`sd/render_clevr_kaggle.py`, see its docstring).

## Figures

Figures 5, 8, 9 and 10 are drawn from the files in `results/`; the values of Figures 3 and 4 are written in their scripts.

```bash
cd figures
python make_fig5.py ../results                            # factor merge vs. number of adapters
python make_fig_extraction.py ../results/exp10-sd/output  # extraction curves and samples
python make_fig_pilot.py ../results/exp10-sd/output       # Stable Diffusion step pilot
python make_fig3.py && python make_fig4.py                # cosine between updates, same and different tasks
```

## License

The code in this repository is released under the [MIT License](LICENSE).
