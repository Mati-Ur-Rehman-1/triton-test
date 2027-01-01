import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import onnx
from huggingface_hub import hf_hub_download


DTYPE_MAP = {
    1: "TYPE_FP32",
    2: "TYPE_UINT8",
    3: "TYPE_INT8",
    4: "TYPE_UINT16",
    5: "TYPE_INT16",
    6: "TYPE_INT32",
    7: "TYPE_INT64",
    9: "TYPE_BOOL",
    10: "TYPE_FP16",
    11: "TYPE_FP64",
    16: "TYPE_BF16",
}


def env(name, default=None):
    v = os.getenv(name)
    return v if v not in (None, "") else default


def ensure_model(model_dir, repo_id, filename, token=None, cache_dir=None):
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "model.onnx"
    if target.exists() and target.stat().st_size > 0:
        print(f"[download] model exists: {target} ({target.stat().st_size} bytes)")
        return target

    hf_dir = Path(cache_dir or os.path.join(tempfile.gettempdir(), "smogy_hf_cache"))
    hf_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] fetching {repo_id}/{filename} -> {target}")
    cached = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=token,
        local_dir=str(hf_dir),
    )
    cached_path = Path(cached)
    # copy/rename atomically into expected Triton filename
    tmp = target.with_suffix(".onnx.tmp")
    shutil.copy2(cached_path, tmp)
    os.replace(tmp, target)
    size = target.stat().st_size
    if size < 1024 * 1024:
        raise RuntimeError(f"downloaded model looks too small: {size} bytes")
    print(f"[download] ready: {target} ({size} bytes)")
    return target


def _dim(dim):
    if dim.dim_value and dim.dim_value > 0:
        return dim.dim_value
    # dynamic / unknown
    return -1


def _shape(tensor):
    dims = [_dim(d) for d in tensor.type.tensor_type.shape.dim]
    if not dims:
        return []
    # drop batch dim for Triton config when batching enabled
    if len(dims) >= 2 and (dims[0] == -1 or dims[0] > 0):
        return dims[1:]
    return dims


def _dtype(tensor):
    elem = tensor.type.tensor_type.elem_type
    return DTYPE_MAP.get(elem, "TYPE_FP32")


def inspect_onnx(model_path):
    m = onnx.load(str(model_path), load_external_data=False)
    g = m.graph
    if not g.input or not g.output:
        raise RuntimeError("ONNX graph missing inputs/outputs")
    inp = g.input[0]
    out = g.output[0]
    return {
        "input_name": inp.name,
        "input_dims": _shape(inp),
        "input_dtype": _dtype(inp),
        "output_name": out.name,
        "output_dims": _shape(out),
        "output_dtype": _dtype(out),
    }


def dims_to_pbtxt(dims):
    return ", ".join(str(d) for d in dims)


def write_config(config_path, model_name, max_batch_size, info, prefer_batch, max_queue_delay_us):
    prefer = [p.strip() for p in prefer_batch.split(",") if p.strip()]
    prefer_block = ""
    if prefer:
        prefer_block = "    preferred_batch_size: [" + ", ".join(prefer) + "]\n"
    content = f'''name: "{model_name}"
backend: "onnxruntime"
max_batch_size: {max_batch_size}

dynamic_batching {{
{prefer_block}    max_queue_delay_microseconds: {max_queue_delay_us}
    preserve_ordering: true
}}

input [
  {{
    name: "{info["input_name"]}"
    data_type: {info["input_dtype"]}
    dims: [ {dims_to_pbtxt(info["input_dims"])} ]
  }}
]

output [
  {{
    name: "{info["output_name"]}"
    data_type: {info["output_dtype"]}
    dims: [ {dims_to_pbtxt(info["output_dims"])} ]
  }}
]

instance_group [
  {{
    count: 1
    kind: KIND_CPU
  }}
]
'''
    Path(config_path).write_text(content, encoding="utf-8")
    print(f"[config] wrote {config_path}")
    print(content)


def main():
    parser = argparse.ArgumentParser(description="Download ONNX model and generate Triton config.pbtxt")
    parser.add_argument("--model-dir", default=env("MODEL_DIR", "/models"))
    parser.add_argument("--model-name", default=env("MODEL_NAME", "smogy_detector"))
    parser.add_argument("--model-version", default=env("MODEL_VERSION", "1"))
    parser.add_argument("--repo-id", default=env("HF_MODEL_REPO", "onnx-community/SMOGY-Ai-images-detector-ONNX"))
    parser.add_argument("--filename", default=env("HF_MODEL_FILE", "onnx/model.onnx"))
    parser.add_argument("--token", default=env("HF_TOKEN") or env("HUGGINGFACE_HUB_TOKEN"))
    parser.add_argument("--cache-dir", default=env("HF_CACHE_DIR"))
    parser.add_argument("--max-batch-size", type=int, default=int(env("MAX_BATCH_SIZE", "16")))
    parser.add_argument("--preferred-batch", default=env("TRITON_PREFERRED_BATCH", "4,8"))
    parser.add_argument("--max-queue-delay-us", type=int, default=int(env("TRITON_MAX_QUEUE_DELAY_US", "200")))
    args = parser.parse_args()

    model_root = Path(args.model_dir) / args.model_name
    version_dir = model_root / args.model_version
    config_path = model_root / "config.pbtxt"

    model_path = ensure_model(version_dir, args.repo_id, args.filename, args.token, args.cache_dir)
    info = inspect_onnx(model_path)
    print(f"[inspect] {info}")
    write_config(config_path, args.model_name, args.max_batch_size, info, args.preferred_batch, args.max_queue_delay_us)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise