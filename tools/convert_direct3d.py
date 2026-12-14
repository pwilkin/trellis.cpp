#!/usr/bin/env python3
"""Download and convert TRELLIS.2 shape_enc + Direct3D-V3 (v1.0/v1.1) + DINOv3 ViT-H/16+ weights to GGUF.

Usage:
    python tools/convert_direct3d.py --out ./models [components...]

Components:
    shape_enc        microsoft/TRELLIS.2-4B shape_enc_next_dc_f16c32_fp16 (~0.71 GB)
    dinov3_vithplus  timm/vit_huge_plus_patch16_dinov3.lvd1689m (~1.68 GB f16)
    d3dv3_512        wushuang98/Direct3D-V3-1.1 shape_transformers_512 (~3.04 GB f16)
    d3dv3_1024       wushuang98/Direct3D-V3-1.1 shape_transformers_1024 (~3.04 GB f16)
    d3dv3_1536       wushuang98/Direct3D-V3-1.1 shape_transformers_1536 (~3.04 GB f16)
"""
import argparse
import json
import os
import struct
import sys
import numpy as np
import gguf
from huggingface_hub import hf_hub_download


def read_safetensors(path):
    """Stream (name, float32 numpy array) from safetensors without loading the whole file."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        items = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        for name, v in items:
            dt = v["dtype"]
            shape = v["shape"]
            o0, o1 = v["data_offsets"]
            fh.seek(base + o0)
            buf = fh.read(o1 - o0)
            if dt == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
            elif dt == "F32":
                arr = np.frombuffer(buf, dtype="<f4").copy()
            elif dt == "F64":
                arr = np.frombuffer(buf, dtype="<f8").astype(np.float32)
            elif dt == "I64":
                arr = np.frombuffer(buf, dtype="<i8").copy()
            elif dt == "I32":
                arr = np.frombuffer(buf, dtype="<i4").copy()
            else:
                raise ValueError(f"unhandled dtype {dt} for {name}")
            arr = arr.reshape(shape) if shape else arr.reshape(())
            yield name, arr


def convert_file(src_path, dst_path, arch, name_tag, cfg_json=None, sparse_conv=False, force_f32=False):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = dst_path + ".partial"
    w = gguf.GGUFWriter(tmp_path, arch)
    w.add_string("general.name", name_tag)
    if cfg_json is not None:
        w.add_string("trellis.config_json", cfg_json)
    n_f16 = n_f32 = total = 0
    max_abs_f16 = 0.0
    for name, arr in read_safetensors(src_path):
        if arr.ndim == 5 and sparse_conv:
            # sparse submanifold conv [Co, Kd, Kh, Kw, Ci] -> [Co, 27, Ci] (ggml ne [Ci, 27, Co])
            co, ci = arr.shape[0], arr.shape[4]
            arr = arr.reshape(co, 27, ci)
        if arr.ndim >= 2 and arr.dtype == np.float32 and not force_f32:
            amax = float(np.max(np.abs(arr))) if arr.size else 0.0
            if amax > max_abs_f16:
                max_abs_f16 = amax
            if amax > 60000.0:
                print(f"  [warn] {name} max|w|={amax:.1f} > 60000, keeping F32", flush=True)
                data = np.ascontiguousarray(arr.astype(np.float32))
                n_f32 += 1
            else:
                data = np.ascontiguousarray(arr.astype(np.float16))
                n_f16 += 1
        else:
            data = np.ascontiguousarray(arr.astype(np.float32) if arr.dtype.kind == "f" else arr)
            n_f32 += 1
        w.add_tensor(name, data)
        total += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp_path, dst_path)
    sz = os.path.getsize(dst_path)
    print(f"  {name_tag:16s} -> {dst_path}  {total:4d} tensors (f16={n_f16}, f32={n_f32}, max|f16|={max_abs_f16:.3f})  {sz/1e9:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models", help="Output directory for GGUF files")
    ap.add_argument("--d3d-repo", default="wushuang98/Direct3D-V3-1.1", help="Direct3D-V3 HF repo (v1.0 or v1.1)")
    ap.add_argument("--f32", action="store_true", help="Keep weights in FP32")
    ap.add_argument("--cleanup-hf", action="store_true", help="Remove downloaded safetensors blob after converting")
    ap.add_argument("components", nargs="*", default=["shape_enc", "dinov3_vithplus", "d3dv3_512", "d3dv3_1024"])
    args = ap.parse_args()

    specs = {
        "shape_enc": ("microsoft/TRELLIS.2-4B", "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors",
                      "ckpts/shape_enc_next_dc_f16c32_fp16.json", "trellis2-shape-enc", True),
        "dinov3_vithplus": ("timm/vit_huge_plus_patch16_dinov3.lvd1689m", "model.safetensors",
                            "config.json", "dinov3-vith16plus", False),
        "d3dv3_512": (args.d3d_repo, "shape_transformers_512/model.safetensors",
                      "shape_transformers_512/config.json", "direct3d-v3-dit", False),
        "d3dv3_1024": (args.d3d_repo, "shape_transformers_1024/model.safetensors",
                       "shape_transformers_1024/config.json", "direct3d-v3-dit", False),
        "d3dv3_1536": (args.d3d_repo, "shape_transformers_1536/model.safetensors",
                       "shape_transformers_1536/config.json", "direct3d-v3-dit", False),
    }

    for comp in args.components:
        if comp not in specs:
            raise SystemExit(f"Unknown component: {comp} (valid: {', '.join(specs)})")
        repo, weight_file, cfg_file, arch, is_sparse = specs[comp]
        dst = os.path.join(args.out, f"{comp}.gguf")
        print(f"[{comp}] downloading {repo}/{weight_file} ...", flush=True)
        wpath = hf_hub_download(repo, weight_file)
        cfg_json = None
        if cfg_file:
            cpath = hf_hub_download(repo, cfg_file)
            with open(cpath, "r", encoding="utf-8") as fh:
                cfg_json = fh.read()
        print(f"[{comp}] converting -> {dst} ...", flush=True)
        convert_file(wpath, dst, arch, comp, cfg_json=cfg_json, sparse_conv=is_sparse, force_f32=args.f32)
        if args.cleanup_hf:
            real = os.path.realpath(wpath)
            if os.path.isfile(real):
                os.remove(real)
                print(f"[{comp}] removed cached blob {real}", flush=True)


if __name__ == "__main__":
    main()
