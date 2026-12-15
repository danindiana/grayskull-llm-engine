#!/usr/bin/env python3
"""
Download Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct from HuggingFace
(no transformers/safetensors dependency required — pure urllib + struct + numpy)
and export clean memory-mappable binary weight packs (.gllm) + simple vocab table
for the pure C++20 grayskull-llm-engine.
"""
import argparse
import json
import os
import struct
import sys
import urllib.request
import numpy as np

HF_BASE = "https://huggingface.co/{repo}/resolve/main/{filename}"

MODELS = {
    "qwen2.5-0.5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ],
    },
    "qwen2.5-3b": {
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
    },
    "qwen3-0.6b": {
        "repo": "Qwen/Qwen3-0.6B",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ],
    },
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ],
    },
    "qwen3.5-4b": {
        "repo": "Qwen/Qwen3.5-4B",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00002.safetensors",
            "model.safetensors-00002-of-00002.safetensors",
        ],
    },
}


def download_file(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"  [cached] {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    print(f"  [downloading] {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "grayskull-llm-engine/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        chunk_size = 4 * 1024 * 1024
        last_pct = -10
        while True:
            buf = resp.read(chunk_size)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10:
                    print(f"    ... {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)", flush=True)
                    last_pct = pct
    os.replace(tmp, dst)
    print(f"  [done] {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")


def load_safetensors_index(model_dir: str):
    """Return dict: tensor_name -> (filepath, dtype, shape, data_offset, nbytes)."""
    st_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    index = {}
    for fname in st_files:
        fpath = os.path.join(model_dir, fname)
        with open(fpath, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        base = 8 + header_len
        for k, v in header.items():
            if k == "__metadata__":
                continue
            off0, off1 = v["data_offsets"]
            index[k] = (fpath, v["dtype"], v["shape"], base + off0, off1 - off0)
    return index


def export_gllm(model_dir: str, out_path: str):
    """
    Export clean flat binary .gllm file:
      - 8 bytes magic: b'GLLM0001'
      - 8 bytes uint64 json_meta_len
      - json_meta bytes (config + tensor directory {name: {shape, dtype, offset, nbytes}})
      - 64-byte aligned raw BF16 tensor payloads (exact uint16 bit patterns, zero conversion loss!)
    """
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        print(f"  [cached gllm] {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
        return
    with open(os.path.join(model_dir, "config.json")) as f:
        raw_cfg = json.load(f)
    cfg = raw_cfg.get("text_config", raw_cfg)
    model_type = cfg.get("model_type", raw_cfg.get("model_type", "qwen2"))
    idx = load_safetensors_index(model_dir)
    # Deterministic order; skip vision encoder tensors for text-only .gllm packs
    names = sorted(k for k in idx.keys() if not k.startswith("model.visual."))
    tensor_meta = {}
    cur_off = 0
    for name in names:
        fpath, dtype, shape, off, nbytes = idx[name]
        # Align each tensor to 64 bytes
        pad = (64 - (cur_off % 64)) % 64
        cur_off += pad
        nelem = int(np.prod(shape))
        # Preserve native F32 for tiny SSM/DeltaNet parameters (A_log, dt_bias); BF16 for all weights
        keep_f32 = (dtype == "F32") and (name.endswith(".A_log") or name.endswith(".dt_bias"))
        out_dtype = "F32" if keep_f32 else "BF16"
        out_bytes = nelem * (4 if keep_f32 else 2)
        tensor_meta[name] = {
            "shape": shape,
            "dtype": out_dtype,
            "offset": cur_off,
            "nbytes": out_bytes,
        }
        cur_off += out_bytes

    rope_params = cfg.get("rope_parameters", {}) or {}
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    meta = {
        "config": {
            "model_type": model_type,
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_hidden_layers": cfg["num_hidden_layers"],
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "head_dim": head_dim,
            "vocab_size": cfg["vocab_size"],
            "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
            "rope_theta": rope_params.get("rope_theta", cfg.get("rope_theta", 1000000.0)),
            "partial_rotary_factor": rope_params.get("partial_rotary_factor", 1.0),
            "attention_bias": cfg.get("attention_bias", model_type == "qwen2"),
            "attn_output_gate": cfg.get("attn_output_gate", False),
            "tie_word_embeddings": cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", True)),
            "bos_token_id": cfg.get("bos_token_id", 151643),
            "eos_token_id": cfg.get("eos_token_id", 151645),
            "layer_types": cfg.get("layer_types", []),
            "linear_conv_kernel_dim": cfg.get("linear_conv_kernel_dim", 4),
            "linear_key_head_dim": cfg.get("linear_key_head_dim", 128),
            "linear_num_key_heads": cfg.get("linear_num_key_heads", 16),
            "linear_value_head_dim": cfg.get("linear_value_head_dim", 128),
            "linear_num_value_heads": cfg.get("linear_num_value_heads", 32),
        },
        "tensors": tensor_meta,
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    # Pad header so payload starts at 64-byte boundary
    header_total = 16 + len(meta_bytes)
    header_pad = (64 - (header_total % 64)) % 64

    tmp = out_path + ".part"
    with open(tmp, "wb") as out:
        out.write(b"GLLM0001")
        out.write(struct.pack("<Q", len(meta_bytes) + header_pad))
        out.write(meta_bytes)
        if header_pad:
            out.write(b" " * header_pad)

        # Open shard handles lazily
        handles = {}
        written = 0
        for name in names:
            fpath, dtype, shape, off, nbytes = idx[name]
            pad = (64 - (written % 64)) % 64
            if pad:
                out.write(b"\x00" * pad)
                written += pad
            if fpath not in handles:
                handles[fpath] = open(fpath, "rb")
            fh = handles[fpath]
            fh.seek(off)
            raw = fh.read(nbytes)
            if dtype == "BF16":
                out.write(raw)
                written += len(raw)
            elif dtype == "F32":
                if tensor_meta[name]["dtype"] == "F32":
                    out.write(raw)
                    written += len(raw)
                else:
                    arr = np.frombuffer(raw, dtype=np.uint32)
                    bf16 = (arr >> 16).astype(np.uint16).tobytes()
                    out.write(bf16)
                    written += len(bf16)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                bf16 = (arr.view(np.uint32) >> 16).astype(np.uint16).tobytes()
                out.write(bf16)
                written += len(bf16)
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {name}")
        for fh in handles.values():
            fh.close()
    os.replace(tmp, out_path)
    print(f"  [exported gllm] {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB, {len(names)} tensors)")


def export_vocab(model_dir: str, out_vocab_path: str):
    """Export lightweight id->piece + BPE merge table for C++ / Python decode."""
    if os.path.exists(out_vocab_path) and os.path.getsize(out_vocab_path) > 1024:
        return
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    added = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    id_to_tok = {}
    for k, v in vocab.items():
        id_to_tok[int(v)] = k
    for k, v in added.items():
        id_to_tok[int(v)] = k
    max_id = max(id_to_tok.keys())
    with open(out_vocab_path, "wb") as out:
        out.write(struct.pack("<I", max_id + 1))
        for i in range(max_id + 1):
            b = id_to_tok.get(i, "").encode("utf-8")
            out.write(struct.pack("<H", len(b)))
            out.write(b)
    print(f"  [exported vocab] {out_vocab_path} ({max_id + 1} tokens)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--models", nargs="+", default=["qwen2.5-0.5b", "qwen2.5-3b"])
    args = ap.parse_args()

    for m in args.models:
        spec = MODELS[m]
        mdir = os.path.join(args.out_dir, m)
        print(f"=== Preparing {m} ({spec['repo']}) ===")
        for fn in spec["files"]:
            url = HF_BASE.format(repo=spec["repo"], filename=fn)
            download_file(url, os.path.join(mdir, fn))
        export_gllm(mdir, os.path.join(mdir, f"{m}.gllm"))
        export_vocab(mdir, os.path.join(mdir, "vocab.bin"))


if __name__ == "__main__":
    main()
