<div align="center">

<h1>GeoTRAM: Geometry-Aware Trajectory State Modeling for Few-Shot Action Recognition</h1>

Zhiqi Miao <sup>1</sup>, Marko Haralović <sup>2,3</sup>, Stanislav Levendeev <sup>2</sup>, Sarvesh Angadi <sup>2</sup>, Jannatul Ferdous <sup>2</sup>,
Dan Ploeșteanu <sup>2</sup>,<br>
Jiapan Guo <sup>1</sup>, Estefanía Talavera <sup>2</sup>

<sup>1</sup> University of Groningen&emsp;&emsp;<sup>2</sup> University of Twente&emsp;&emsp;<sup>3</sup> University of Zagreb

[![arXiv](https://img.shields.io/badge/arXiv-2610.38482-b31b1b)](https://arxiv.org/abs/2610.38482)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-blue)](https://arxiv.org/pdf/2610.38482)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://miaomeow98.github.io/GeoTRAM-project-page/)

</div>

Official implementation of GeoTRAM: Geometry-Aware Trajectory State Modeling for Few-Shot Action Recognition, accepted at [WACV 2027](https://wacv.thecvf.com) (Main Conference Track).
GeoTRAM combines quality-filtered point sampling, explicit modeling of evolving 2.5D trajectory states and local geometric interactions,complementary multi-cue spatio-temporal modeling, and action-guided dual-branch trajectory matching for few-shot action recognition.

## Repository Layout

```text
GeoTRAM/
├── configs/                        # Per-dataset YAML configs
├── geotram/                        # Core implementations
├── point_tracking/                 # Point sampling and tracking implementations
├── tools/                          # Entry to train and test
├── results/                        # Default output directory
├── GeoTRAM_runner.sh               # Example bash script for GeoTRAM
├── GeoTRAM_S_runner.sh             # Example bash script for GeoTRAM-S
├── requirements.txt                # Environment Setup
└── Opt__VideoDepthAnything_repo/   # (Optional) VDA as depth estimator
```

## 1. Environment

We recommend **Python 3.10** and **PyTorch 2.1.1 (CUDA 12.1)**.

```bash
conda create -n geotram_env python=3.10.4 -y
conda activate geotram_env
pip install -r requirements.txt
```

## 2. Data Preparation

GeoTRAM needs two roots:

| Variable | Meaning |
|----------|---------|
| `DATA_DIR` | FSAR datasets |
| `GEOTRAM_PT_DATA` | Our point-tracking features + few-shot splits |

**FSAR datasets.** Prepare SSv2 / UCF101 / HMDB51 / Kinetics following [TATs](https://github.com/pulkitkumar95/tats) or [Trokens](https://github.com/pulkitkumar95/trokens).

**Point tracking & splits.** Download [GeoTRAM_PT_data](https://huggingface.co/datasets/Mhara/GeoTRAM_data) into `$GEOTRAM_PT_DATA`, keeping its folder structure:

```bash
huggingface-cli download Mhara/GeoTRAM_data --repo-type dataset --local-dir "$GEOTRAM_PT_DATA"
```

The few-shot split files in `$GEOTRAM_PT_DATA/few_shot_info/` are read directly by the code, so no extra setup is needed for them. Point-tracking features are stored under
`$GEOTRAM_PT_DATA/point_tracking/<subset>/<POINT_INFO.NAME>/<dataset>/feat_dump/`,
while the code reads them from `$GEOTRAM_PT_DATA/<POINT_INFO.NAME>/<dataset>/feat_dump/`.
Run this once to link each downloaded feature folder to the location the code expects:

```bash
cd "$GEOTRAM_PT_DATA"
for d in point_tracking/*/*/*/; do
  d=${d%/}; info=$(basename "$(dirname "$d")"); ds=$(basename "$d")
  mkdir -p "$info" && ln -sfn "$PWD/$d" "$info/$ds"
done
```

For example, this creates `cotracker3_spectral_sampling/hmdb51` -> `point_tracking/hmdb51/cotracker3_spectral_sampling/hmdb51`.

## 3. Run GeoTRAM

### Use one shared runner:

- `GeoTRAM_runner.sh` — GeoTRAM
- `GeoTRAM_S_runner.sh` — GeoTRAM-S (more lightweight version as mentioned in the paper)

**(Note-1) Config priority** (later overrides earlier: ① < ② < ③ ):

① code defaults (geotram/config/defaults.py + custom_config.py)
< ② YAML file (--cfg / CONFIG_TO_USE)
< ③ command-line opts (KEY VALUE pairs after --cfg in the runner)


**(Note-2) How to select the dataset.**  
Project reads `TRAIN.DATASET` / `TEST.DATASET` from the YAML pointed to by `CONFIG_TO_USE`. To switch dataset, only change `CONFIG_TO_USE` in the runner (each YAML already sets the correct dataset name).

### Next:
1. Edit the runner: set `DATA_DIR`, `GEOTRAM_PT_DATA`, `K_SHOT`, etc., and set `CONFIG_TO_USE` using the table below.

2. Launch:

```bash
bash GeoTRAM_runner.sh
# or: bash GeoTRAM_S_runner.sh
```

| Dataset | Set `CONFIG_TO_USE` to | Dataset name inside YAML |
|---------|------------------------|--------------------------|
| SSv2-Small | `configs/ssv2_small/GeoTRAM_ssv2_small.yaml` | `Ssv2` (+ `SSV2.SPLIT: ssv2_small`) |
| SSv2-Full | `configs/ssv2_full/GeoTRAM_ssv2_full.yaml` | `Ssv2` (+ `SSV2.SPLIT: ssv2_full`) |
| UCF101 | `configs/ucf101/GeoTRAM_ucf101.yaml` | `UCF101` |
| HMDB51 | `configs/hmdb51/GeoTRAM_hmdb51.yaml` | `HMDB51` |
| Kinetics-400 | `configs/kinetics400/GeoTRAM_Kinetics.yaml` | `K400` |

One run of the script including both training then testing (`TRAIN.ENABLE` / `TEST.ENABLE` in the YAML). Checkpoints and logs go to `OUTPUT_DIR` (default: `./results`).

## Acknowledgments

This codebase builds upon [TATs](https://github.com/pulkitkumar95/tats) and [Trokens](https://github.com/pulkitkumar95/trokens), and uses [DINOv2](https://github.com/facebookresearch/dinov2) features and [CoTracker](https://github.com/facebookresearch/co-tracker) point tracks. We sincerely thank the authors of these works, as well as the broader computer vision and few-shot action recognition community, for their open-source code and resources.

## License

The original GeoTRAM code is released under the [MIT License](LICENSE). Third-party code included in this repository keeps its own license; see [NOTICE](NOTICE) and [licenses/](licenses/). Pretrained models, datasets and the released point-tracking features are subject to the terms of their original providers.

## Citation

If you find this work helpful, please consider giving us a star and citing our paper:

```bibtex
@article{miao2026geotram,
  title={Geometry-Aware Trajectory State Modeling for Few-Shot Action Recognition},
  author={Miao, Zhiqi and Haralović, Marko and Levendeev, Stanislav and Angadi, Sarvesh and Ferdous, Jannatul and Ploesteanu, Dan-Cristian and Guo, Jiapan and Talavera, Estefanía},
  journal={arXiv preprint arXiv:2610.38482},
  year={2026}
}
```


