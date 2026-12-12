#!/bin/bash
# Export an Inkling-2-Small EXL3 TP3 core for NVIDIA Hyperflare.
# usage: MODEL=/path/to/Inkling-2-Small-EXL3-3.17bpw FLARE_DIR=/path/to/ink2flare ./hyperflare_export.sh
# env:   GPUS=0,1,2
#        MAX_CONCURRENCY=4
#        PREFILL_CHUNK=4096
#        PREFILL_FP8=1           1: FP8 E4M3 prefill MoE (default); 0: FP16 prefill MoE
#        DRAFT_MLP_QUANT=mxfp8   mxfp8 (default) | nvfp4 | bf16
#        VIEW                    directory for the TP3 checkpoint view (default: $FLARE_DIR/views/inkling2-small-exl3)
set -euo pipefail
: "${MODEL:?set MODEL to the checkpoint directory}" "${FLARE_DIR:?set FLARE_DIR to the staged Hyperflare directory}"

VIEW=${VIEW:-$FLARE_DIR/views/inkling2-small-exl3}
GPUS=${GPUS:-0,1,2}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-4}
PREFILL_CHUNK=${PREFILL_CHUNK:-4096}

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$FLARE_DIR/flare-bin/flare:$PATH
export B12X_OVERLAY=$FLARE_DIR/b12x-overlay
export PYTHONPATH=$B12X_OVERLAY:$FLARE_DIR/flare-core:$FLARE_DIR/hyperflare-recipes${PYTHONPATH:+:$PYTHONPATH}
export FLARE_INKLING2_EXL3_PREFILL_FP8=${PREFILL_FP8:-1}
export FLARE_INKLING2_DRAFT_MLP_QUANT=${DRAFT_MLP_QUANT:-mxfp8}

# Build a lightweight symlink view adding tp_pad_world=3 and the BF16 mtp.safetensors precision group
mkdir -p "$VIEW"
"$FLARE_DIR/flare-core/.venv/bin/python" - "$MODEL" "$VIEW" <<'PY'
import json, os, sys
from pathlib import Path
from safetensors import safe_open

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
for p in src.iterdir():
    if p.name in ("config.json", "hf_quant_config.json"):
        continue
    link = dst / p.name
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(p, link)

cfg = json.loads((src / "config.json").read_text())
cfg.setdefault("inkling2_exl3", {})["tp_pad_world"] = 3
cfg["inkling2_exl3"].pop("pad_tp3", None)
(dst / "config.json").write_text(json.dumps(cfg, indent=2))

mtp = src / "mtp.safetensors"
if mtp.exists():
    with safe_open(mtp, framework="pt", device="cpu") as f:
        names = sorted(f.keys())
    qcfg = {
        "mtp": {
            "parameter_groups": [{
                "compute_dtype": "bfloat16",
                "output_dtype": "bfloat16",
                "required_activation_quantization": None,
                "tensors": names,
                "weight_block_shape": [],
                "weight_transform": "cast",
            }]
        }
    }
    (dst / "hf_quant_config.json").write_text(json.dumps(qcfg))
PY

exec "$FLARE_DIR/flare-core/.venv/bin/python" -m hyperflare_recipes.cli export "$VIEW" \
  --gpus "$GPUS" --language-model-only \
  --max-concurrency "$MAX_CONCURRENCY" --prefill-chunk-size "$PREFILL_CHUNK" \
  --draft-head-quantization nvfp4 --markov-head-quantization nvfp4 \
  --verbose "$@"
