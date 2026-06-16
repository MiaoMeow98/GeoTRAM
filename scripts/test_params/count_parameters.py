#!/usr/bin/env python3
"""Count GeoTRAM parameters for a directory of configs."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path = [
    p for p in sys.path
    if not (os.path.isdir(p) and "trokens" in os.listdir(p))
]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "vda_repo"))
sys.path.insert(0, str(PROJECT_ROOT / "vda_repo" / "vda_utils"))

import torch  # noqa: E402

from trokens.config.defaults import assert_and_infer_cfg, get_cfg  # noqa: E402
from trokens.models import build_model  # noqa: E402
from trokens.utils.misc import params_count  # noqa: E402


DEFAULT_CONFIG_DIR = (
    PROJECT_ROOT
    / "configs"
    / "GeoTRAM"
    / "ssv2_small"
    / "parameter_count_testing"
)
DEFAULT_CSV = PROJECT_ROOT / "results" / "parameters.csv"
DEFAULT_JSON = PROJECT_ROOT / "results" / "parameters.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--output-csv", default=str(DEFAULT_CSV))
    parser.add_argument("--output-json", default=str(DEFAULT_JSON))
    parser.add_argument(
        "--pattern",
        default="*.yaml",
        help="Glob pattern inside --config-dir. Default: *.yaml",
    )
    parser.add_argument(
        "--include-depth-wrapper",
        action="store_true",
        help=(
            "Do not force MODEL.USE_PRECOMPUTED_DEPTH=True. By default the "
            "online depth estimator is excluded so counts isolate GeoTRAM modules."
        ),
    )
    parser.add_argument(
        "opts",
        nargs=argparse.REMAINDER,
        help="Extra KEY VALUE config overrides, same style as tools/run_net.py.",
    )
    return parser.parse_args()


def config_sort_key(path):
    prefix = path.stem.split("_", 1)[0]
    return (int(prefix) if prefix.isdigit() else 10**9, path.stem)


def module_param_counts(model):
    counts = {}
    for module_name, module in model.named_modules():
        name = module_name or "__root__"
        total = 0
        trainable = 0
        for param in module.parameters(recurse=False):
            num_params = param.numel()
            total += num_params
            if param.requires_grad:
                trainable += num_params
        if total:
            counts[name] = {
                "total_params": int(total),
                "trainable_params": int(trainable),
            }
    return counts


def cfg_summary(cfg):
    fusion = cfg.MODEL.FUSION
    motion = cfg.MODEL.MOTION_MODULE
    return {
        "point_dim": int(cfg.POINT_INFO.POINT_DIM),
        "hod_orientation_hist_type": str(cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE),
        "use_depth": bool(cfg.MODEL.USE_DEPTH),
        "use_precomputed_depth": bool(cfg.MODEL.USE_PRECOMPUTED_DEPTH),
        "fusion_type": str(fusion.TYPE),
        "final_fusion_type": str(fusion.FINAL_FUSION_TYPE),
        "cross_attention_along_dim": str(fusion.CROSS_ATTENTION_ALONG_DIM),
        "self_attention_use_ffn": bool(fusion.SELF_ATTENTION_USE_FFN),
        "self_attention_use_pos_encoding": bool(
            fusion.SELF_ATTENTION_USE_POS_ENCODING
        ),
        "self_attention_pos_encoding_type": str(
            fusion.SELF_ATTENTION_POS_ENCODING_TYPE
        ),
        "use_hod_motion_module": bool(motion.USE_HOD_MOTION_MODULE),
        "use_cross_motion_module": bool(motion.USE_CROSS_MOTION_MODULE),
        "inner_motion_module_type": str(motion.INNER_MODULE_TYPE),
        "inter_motion_module_type": str(motion.INTER_MODULE_TYPE),
    }


def load_cfg(config_path, opts, include_depth_wrapper):
    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))
    cfg.merge_from_list(
        [
            "NUM_GPUS",
            0,
            "TRAIN.ENABLE",
            False,
            "TEST.ENABLE",
            False,
            "DATA_LOADER.NUM_WORKERS",
            0,
        ]
    )
    if not include_depth_wrapper:
        cfg.merge_from_list(["MODEL.USE_PRECOMPUTED_DEPTH", True])
    if opts:
        cfg.merge_from_list(opts)
    return assert_and_infer_cfg(cfg)


def count_config(config_path, args):
    cfg = load_cfg(config_path, args.opts, args.include_depth_wrapper)
    model = build_model(cfg)
    model.eval()
    total_params, trainable_params = params_count(model)
    result = {
        "config_path": str(config_path),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "non_trainable_params": int(total_params - trainable_params),
        "config_summary": cfg_summary(cfg),
        "params_per_module": module_param_counts(model),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    args = parse_args()
    config_dir = Path(args.config_dir)
    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob(args.pattern), key=config_sort_key)
    if not config_paths:
        raise FileNotFoundError(f"No configs matched {config_dir / args.pattern}")

    results = {}
    rows = []
    for config_path in config_paths:
        name = config_path.stem
        print(f"[params] {name}", flush=True)
        try:
            result = count_config(config_path, args)
            results[name] = result
            row = {
                "name": name,
                "status": "ok",
                "error": "",
                "config_path": result["config_path"],
                "total_params": result["total_params"],
                "trainable_params": result["trainable_params"],
                "non_trainable_params": result["non_trainable_params"],
            }
            row.update(result["config_summary"])
        except Exception as exc:
            results[name] = {
                "config_path": str(config_path),
                "status": "error",
                "error": repr(exc),
            }
            row = {
                "name": name,
                "status": "error",
                "error": repr(exc),
                "config_path": str(config_path),
                "total_params": "",
                "trainable_params": "",
                "non_trainable_params": "",
            }
        rows.append(row)

    all_keys = []
    for row in rows:
        for key in row:
            if key not in all_keys:
                all_keys.append(key)

    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)

    with output_json.open("w") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)

    print(f"Wrote {output_csv}")
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
