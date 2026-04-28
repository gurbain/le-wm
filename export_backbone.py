"""Download a paper-released LeWM checkpoint and export the encoder.

Pulls `weights.pt` + `config.json` from the LeWM HuggingFace collection
(`quentinll/lewm-{env}`), filters the state_dict to keep only the encoder
and projector parameters, and writes a clean two-key state_dict bundle
plus a sidecar config — the artefacts a downstream LeRobot policy needs
to instantiate the LeWM vision backbone.

Output:
    <out_dir>/encoder_backbone.pt          # {"encoder": ..., "projector": ...}
    <out_dir>/encoder_backbone_config.json # ViT config + provenance

Usage:
    python export_backbone.py --env pusht --out_dir backbones/pusht
    python export_backbone.py --repo_id quentinll/lewm-cube
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

ENV_TO_REPO = {
    "pusht": "quentinll/lewm-pusht",
    "tworooms": "quentinll/lewm-tworooms",
    "cube": "quentinll/lewm-cube",
    "reacher": "quentinll/lewm-reacher",
}

EXPECTED_PREFIXES = ("encoder.", "predictor.", "action_encoder.", "projector.", "pred_proj.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download + export a LeWM encoder backbone.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--env", choices=list(ENV_TO_REPO.keys()),
                   help="Paper env to load (resolves to quentinll/lewm-<env>).")
    g.add_argument("--repo_id", help="HuggingFace repo_id (overrides --env).")
    p.add_argument("--revision", default=None,
                   help="HuggingFace revision (commit/tag/branch). Default: main.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Where to write the exported artefacts. "
                        "Defaults to ./backbones/<env> for --env, "
                        "or ./backbones/<repo_basename> for --repo_id.")
    return p.parse_args()


def resolve_out_dir(args: argparse.Namespace, repo_id: str) -> Path:
    if args.out_dir is not None:
        return args.out_dir
    leaf = args.env if args.env else repo_id.split("/")[-1]
    return Path("./backbones") / leaf


def split_by_module(state_dict: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Group a flat state_dict by its top-level module prefix."""
    groups: dict[str, dict] = {}
    for key, value in state_dict.items():
        prefix, _, rest = key.partition(".")
        groups.setdefault(prefix, {})[rest] = value
    return groups


def main():
    args = parse_args()
    repo_id = args.repo_id or ENV_TO_REPO[args.env]
    print(f"[export] repo={repo_id}  revision={args.revision or 'main'}")

    weights_path = hf_hub_download(repo_id, "weights.pt", revision=args.revision)
    config_path = hf_hub_download(repo_id, "config.json", revision=args.revision)
    print(f"[export] downloaded weights -> {weights_path}")
    print(f"[export] downloaded config  -> {config_path}")

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise SystemExit(f"unexpected payload type in weights.pt: {type(state_dict).__name__}")

    groups = split_by_module(state_dict)
    unknown = set(groups) - {p[:-1] for p in EXPECTED_PREFIXES}
    if unknown:
        raise SystemExit(
            f"unexpected top-level module(s) in state_dict: {sorted(unknown)} — "
            f"expected only {EXPECTED_PREFIXES}"
        )
    if "encoder" not in groups or "projector" not in groups:
        raise SystemExit(
            f"missing 'encoder' or 'projector' module in state_dict; got {sorted(groups)}"
        )

    encoder_sd = groups["encoder"]
    projector_sd = groups["projector"]
    enc_n = sum(v.numel() for v in encoder_sd.values())
    proj_n = sum(v.numel() for v in projector_sd.values())
    print(f"[export] encoder  : {len(encoder_sd):>3} tensors / {enc_n:>10,} weights")
    print(f"[export] projector: {len(projector_sd):>3} tensors / {proj_n:>10,} weights")

    with open(config_path) as f:
        full_config = json.load(f)
    encoder_cfg = full_config.get("encoder", {})
    projector_cfg = full_config.get("projector", {})

    out_dir = resolve_out_dir(args, repo_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone_path = out_dir / "encoder_backbone.pt"
    config_out = out_dir / "encoder_backbone_config.json"

    torch.save({"encoder": encoder_sd, "projector": projector_sd}, backbone_path)

    metadata = {
        "source": {
            "repo_id": repo_id,
            "revision": args.revision or "main",
            "files": ["weights.pt", "config.json"],
        },
        "encoder": {
            "kind": "huggingface_vit",
            "size": encoder_cfg.get("size"),
            "patch_size": encoder_cfg.get("patch_size"),
            "image_size": encoder_cfg.get("image_size"),
            "use_mask_token": encoder_cfg.get("use_mask_token"),
            "hidden_size": _hidden_size_for(encoder_cfg.get("size")),
        },
        "projector": {
            "input_dim": projector_cfg.get("input_dim"),
            "output_dim": projector_cfg.get("output_dim"),
            "hidden_dim": projector_cfg.get("hidden_dim"),
        },
        "input_normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    }
    with config_out.open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[export] wrote {backbone_path}")
    print(f"[export] wrote {config_out}")


def _hidden_size_for(size: str | None) -> int | None:
    return {"tiny": 192, "small": 384, "base": 768, "large": 1024, "huge": 1280}.get(size)


if __name__ == "__main__":
    main()
