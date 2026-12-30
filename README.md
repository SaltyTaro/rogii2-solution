# ROGII Wellbore Curve Tracing (rogii-2-wellbore-curve-tracing): reproduction package

Team Salty Taro, private leaderboard 0.9208 (5th). Submission 60180632, "d20-hybrid".
How the solution works: [SOLUTION.md](SOLUTION.md). This file: how to run it.

No external data was used. The only outside inputs are ImageNet-pretrained encoders, downloaded automatically
(links below).

## Two ways to run it

| | What runs | Time |
|---|---|---|
| **From scratch** | everything, starting with ImageNet encoders | about 160 GPU hours and 6 days of CPU |
| **From our network weights** | no network is trained; inference and all fitted selection stages run | about 30 GPU hours and 5 days of CPU |

The commands are the same. For the second way, unpack the three `weights-*.tar` archives of [release v1.0](https://github.com/SaltyTaro/rogii2-solution/releases/tag/v1.0) (186 files, 4.0 GB) in
`/data/rogii/supplied` (paths and hashes in `WEIGHTS.csv`), run `export SUPPLIED=/data/rogii/supplied` first, and use `replay` in stage 9 as shown below.

## Hardware

* **GPU stages:** one NVIDIA GPU with 24 GB or more. We used one L40S (48 GB, 16 vCPU) for most runs, and Kaggle's
  2x T4 for the five oldest ones.
* **CPU stages:** we used 64 cores (AMD EPYC), 256 GB RAM and a 512 GB disk, which was tight. **Plan 1 TB.**
  `run/80_refinement.sh` needs a RAM disk with 120 GB free (`/dev/shm`, or set `CACHE_PARENT`). It clears its scratch
  arrays after each part and uses its own private folder there.

## Setup

1. Put the code in `~/rogii`. Several scripts use that path and `/data/rogii` directly; the `Dockerfile` sets it up.
2. `pip install -r requirements-cpu.txt` (Python 3.12.3, Ubuntu 24.04), and `requirements-gpu.txt` on the GPU machine.
3. Unpack the competition files into `/data/rogii` under their original names: `train_images_b01` ... `b12`,
   `train_masks_b01` ... `b12`, `train_curves_b01.csv` ... `b12.csv`, `test_images_01`, `test_images_02`, `metric.py`,
   `sample_submission.csv`, `train_manifest.csv`.

If the GPU and CPU machines are different, they must share `/data`, or you copy each stage's outputs across.

## Order of commands

| # | Command | Runs on | Our time | Makes |
|---|---|---|---:|---|
| 0 | `bash run/00_prepare.sh` | CPU | 1.5 h | zone crops, count masks, input folders |
| 1 | `bash run/10_train_unets.sh A`, then `B`; `C`, `D`, `E` in any order | GPU | 125 h | 16 segmentation + embedding networks, maps of batch 12 and test |
| 2 | `bash run/20_infer_full.sh` | GPU | 6 h | maps of the uncut batch 12 scans |
| 3 | `bash run/30_decode.sh` | CPU | 3 h | curves from every model's maps |
| 4 | `bash run/31_pools_crop.sh` | CPU | 45 h | pools, selectors and stack on batch 12 zone crops |
| 5 | `bash run/40_retracer.sh` | GPU + CPU | 20 h + 3 h | two re-tracer networks, the gates of their edits |
| 6 | `bash run/50_fullscan.sh` | CPU | 45 h | the same learned stages on uncut scans, stack 14g |
| 7 | `bash run/60_retrace_final.sh` | GPU + CPU | 6 h + 3 h | four re-tracer passes on the test file |
| 8 | `bash run/70_sections_tracks_wraps.sh` | GPU + CPU | 8 h + 8 h | page-layout networks, gap filling, swap repair |
| 9 | `bash run/80_refinement.sh fit`, or `... replay $SUPPLIED` | CPU | 40 h, or 12 h | about 150 small models that refine the curves |
| 10 | `bash run/90_final.sh` | CPU | 10 min | **`/data/rogii/subs/final/submission.csv.zip`** |

Every finished network run is kept, so an interrupted GPU stage continues where it stopped. `31` and `50` take a step
name as an argument, to repeat one step.

## Checkpoints along the way

Scores of `metric.py`, batch 12 (415 wells, held out of the training of every network):

| After | File | Batch 12 | Public | Private |
|---|---|---:|---:|---:|
| 3 | `eval/v19lb12-split` (best single model) | 0.8349 | 0.8325 | |
| 4 | `eval/sx-x9-p14mr9` (stack on crops) | 0.9010 | 0.8992 | |
| 6 | `subs/v4p14g-r9-s2` (stack on full scans) | 0.8990 | 0.9017 | |
| 7 | `eval/rtb4-emb-g`, `subs/rtb4t-e-e-bf` | 0.9058 | 0.9046 | |
| 8 | `eval/` `subs/` `rtb4*-b41fjswz-bfy` | 0.9115 | 0.9099 | |
| 9 | `d17-ink` | 0.9177 | 0.9137 | |
| 9 | `d18-crest` | 0.9206 | 0.9159 | |
| 9 | `d19-summit` | 0.9225 | 0.9175 | 0.9195 |
| 9 | `d20-track` | 0.9236 | 0.9178 | 0.9206 |
| 9 | `d20-guard` | 0.9250 | 0.9176 | 0.9211 |
| **10** | **`final`** | **0.9247** | **0.9181** | **0.9208** |

If a retrained chain drifts, this table shows the stage where it happened.

## What is and is not deterministic

* Seeds are fixed in every configuration. The GPU data loaders also mix in the clock, so a retrained network is not
  bit-identical. Retrained networks change the maps slightly, and every later stage is fitted on those maps.
* **Training length is set in hours, not steps** (`train_hours` in `kernels/unet/unet.py` and `kernels/retrace/retrace.py`).
  On a slower GPU raise it in proportion. One L40S processes about 63 tiles/s with ResNet-34, two T4s about 28.
* Our run of the very first network stopped after about 7.5 of its 9.5 hours (out of memory); the next run continues from
  its best checkpoint.
* With the supplied checkpoints, stages 9 and 10 gave byte-identical curves when we repeated them on the same machine. Use the thread counts in the scripts: other counts change the last digits of some sums.
* Some parallel steps write their tables in a different row order from run to run, and the tree models fitted on them
  then differ slightly (see the check of stage 8 below).

## What we checked in this package

We ran the packaged scripts again on our CPU machine. Each check started from the outputs of the stage before it, with our
old results for that stage hidden:

| Check | Result |
|---|---|
| Stages 0-8: order of the commands, arguments and input files | every input is made by an earlier step |
| Stages 0, 3, 4, 6 and the CPU parts of 5 and 7, starting from an empty folder with 49 batch 12 and 42 test wells | complete |
| Stage 8, CPU part, all wells | batch 12 0.911475 (original 0.911474); on test the two files agree to 0.9996 on average when one is scored against the other with `metric.py` (lowest well 0.990) |
| Training code of every network | short CPU runs only |
| Stage 9 `replay` with the supplied models, all wells | all 19 intermediate results byte-identical to ours, for batch 12 and for test |
| Stage 10 on that output | **the submitted file: all 1,000 test wells identical to submission 60180632**, batch 12 0.924688 |
| Stage 9 `fit`, shortened: 40 wells per training batch, most test wells cut to two windows, most networks trained for one epoch | dec17 to dec19 complete |
| The same for dec20 and stage 10, starting from our dec19 output, with two of its networks taken from the supplied models | complete; batch 12 0.9239 (ours 0.9247) |
| dec20's three networks that train on the scans of batches 1-11, all 5,498 wells, one epoch or 300 steps | complete |

Stage 9 `fit` needs all 5,498 training wells of batches 1-11: one step counts them and stops if any is missing.

Not checked: we have not repeated the full-length training, or the whole chain from scratch in one go. It was built up over
a month, one stage at a time. After retraining, compare with the table of checkpoints above.

## Weights

`WEIGHTS.csv` lists every supplied checkpoint with its size, SHA-256 and path below `/data/rogii/supplied`.

Pretrained encoders (Hugging Face, downloaded by `timm` / `segmentation_models_pytorch` on first use):

| Encoder | Used by | Link | License |
|---|---|---|---|
| ResNet-34 | runs in chains A, B | https://huggingface.co/smp-hub/resnet34.imagenet (revision 7a57b34f) | torchvision weights |
| ConvNeXt-T | chain C | https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k | Apache-2.0 |
| ConvNeXt-S | chain D | https://huggingface.co/timm/convnext_small.in12k_ft_in1k | Apache-2.0 |
| ConvNeXt-B | chain E | https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k | Apache-2.0 |
| ConvNeXt-T | secnet, zonenet, wrapnet | https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k | Apache-2.0 |
| ResNet-34d | secnet's second model (trained by the script, not used) | https://huggingface.co/timm/resnet34d.ra2_in1k | Apache-2.0 |

## Folders

* `run/`: the stage scripts above, and `run/splits/` (the fixed split of batch 12: 313 development, 102 reserve wells)
* `kernels/`: networks trained on a GPU. `kernels/unet/history/` holds the versions the five oldest runs used
* `prep/`: training inputs. `pipeline/`: maps to curves, candidate pools, selectors
* `experiments/`: the later stages. `eval/<name>` is always batch 12, `subs/<name>` always test

## License

MIT, see [LICENSE](LICENSE). The competition data is not included: get it from the competition page, under its rules.
