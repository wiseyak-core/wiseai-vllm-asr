# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a model folder vLLM serves as `IndicCanaryGatedForConditionalGeneration`.

Inputs are the base IndicCanary folder (e.g. the `bodhan-ai/indic-transcribe-core`
snapshot) and an adapter folder written by `trainer_indic_transcribe`
(`gated_adapter.json` + `gated_adapter.safetensors`). The output folder holds:

- every base file, unchanged, except `config.json`;
- `config.json` with the gated architecture and a `gated_adapter` block (the
  adapter's `gated_adapter.json`);
- `gated_adapter.safetensors`, unrenamed: the model's `load_weights` maps the
  trainer's key names.

Usage:
    python build_checkpoint.py BASE_DIR ADAPTER_DIR OUT_DIR [--symlink]

`--symlink` links the large files instead of copying them (absolute targets, so
mount them at the same paths if the folder is used inside a container).
"""

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

ARCH = "IndicCanaryGatedForConditionalGeneration"
BASE_ARCH = "IndicCanaryForConditionalGeneration"
ADAPTER_CONFIG = "gated_adapter.json"
ADAPTER_WEIGHTS = "gated_adapter.safetensors"
REQUIRED_SETTINGS = ("gate_hidden_dim", "gate_activation")
SKIP = {"config.json", "__pycache__", ".gitattributes"}


def safetensors_keys(path: Path) -> list[str]:
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    return [k for k in header if k != "__metadata__"]


def check_adapter(adapter_dir: Path) -> dict:
    settings = json.loads((adapter_dir / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_SETTINGS if k not in settings]
    if missing:
        sys.exit(f"{adapter_dir / ADAPTER_CONFIG}: missing {missing}")

    keys = safetensors_keys(adapter_dir / ADAPTER_WEIGHTS)
    roots = {k.split(".", 1)[0] for k in keys}
    unexpected = roots - {"layer", "gate", "lang_logit", "default_logit"}
    if unexpected or not {"layer", "gate"} <= roots:
        sys.exit(
            f"{adapter_dir / ADAPTER_WEIGHTS}: unexpected key roots {sorted(roots)}"
        )
    learned = settings.get("lang_trainable") and settings.get("lang_gate_ids")
    if learned and "lang_logit" not in roots:
        sys.exit("lang_trainable is set but the weights have no lang_logit")
    if settings.get("adapt_ids") is not None and "default_logit" not in roots:
        sys.exit("adapt_ids is set but the weights have no default_logit")
    return settings


def place(src: Path, dst: Path, symlink: bool) -> None:
    src = src.resolve()
    if symlink:
        dst.symlink_to(src)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_dir", type=Path)
    parser.add_argument("adapter_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--symlink", action="store_true")
    args = parser.parse_args()

    config = json.loads((args.base_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != [BASE_ARCH]:
        sys.exit(f"base config.json architectures is {config.get('architectures')}")
    settings = check_adapter(args.adapter_dir)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    for src in sorted(args.base_dir.iterdir()):
        if src.name in SKIP or src.name == ADAPTER_WEIGHTS or src.is_dir():
            continue
        place(src, args.out_dir / src.name, args.symlink)
    place(
        args.adapter_dir / ADAPTER_WEIGHTS, args.out_dir / ADAPTER_WEIGHTS, args.symlink
    )

    config["architectures"] = [ARCH]
    config["gated_adapter"] = settings
    (args.out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_dir} ({ARCH}, adapter {args.adapter_dir})")


if __name__ == "__main__":
    main()
