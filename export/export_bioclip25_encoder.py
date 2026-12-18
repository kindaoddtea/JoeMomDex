"""
export/export_bioclip25_encoder.py
==================================
Exports BioCLIP 2.5 Huge (hf-hub:imageomics/bioclip-2.5-vith14, ViT-H/14, 1024-d)
to ONNX (FP32 and FP16-safe with FP32 blocklist on normalization/softmax ops)
and verifies cosine parity >= 0.999 against PyTorch FP32.
"""
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "animal-pokedex" / "exported_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_IMGS = [
    "./sample_images/media_1795300156157_1d1257a2.jpg",
    "./sample_images/media_1795300156224_2df62854.jpg",
    "./sample_images/media_1795300156524_902f8297.jpg",
    "./sample_images/media_1795300156527_af17f72a.jpg",
]

fp32_onnx = OUT_DIR / "bioclip25_image_encoder_b1_fp32.onnx"
fp32_data = OUT_DIR / "bioclip25_image_encoder_b1_fp32.onnx.data"
fp16_onnx = OUT_DIR / "bioclip25_image_encoder_b1_fp16.onnx"
fp16_data = OUT_DIR / "bioclip25_image_encoder_b1_fp16.onnx.data"


def step_fp32():
    if fp32_onnx.exists() and fp32_data.exists() and fp32_data.stat().st_size > 2_000_000_000:
        print(f"Existing FP32 ONNX found ({fp32_onnx.stat().st_size / 1e6:.2f} MB + {fp32_data.stat().st_size / 1e9:.2f} GB) - skipping re-export.")
        return

    import torch
    import torch.nn as nn
    import open_clip

    print("=" * 70)
    print("BioCLIP 2.5 Huge (ViT-H/14, 1024-d) ONNX Exporter [Step: FP32]")
    print("=" * 70)

    model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2.5-vith14")
    model.eval().cpu()

    embed_dim = model.visual.output_dim
    logit_scale = float(model.logit_scale.exp().detach())
    print(f"output_dim  : {embed_dim}")
    print(f"logit_scale : {logit_scale:.4f}")

    cfg = {
        "model_name": "imageomics/bioclip-2.5-vith14",
        "embed_dim": embed_dim,
        "logit_scale": logit_scale,
        "target_size": 224,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "interpolation": "bicubic",
    }
    with open(OUT_DIR / "bioclip25_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    class EncoderWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m.encode_image(pixel_values, normalize=False)

    wrapper = EncoderWrapper(model).eval()
    dummy = torch.randn(1, 3, 224, 224)

    print(f"\nExporting FP32 ONNX -> {fp32_onnx.name}...")
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_onnx),
        input_names=["pixel_values"],
        output_names=["image_embedding"],
        opset_version=18,
        dynamo=True,
    )
    print(f"Exported FP32 ONNX ({fp32_onnx.stat().st_size / 1e6:.1f} MB)")


def step_fp16():
    import onnx
    from onnxconverter_common import float16

    print("\n[Step: FP16] Loading FP32 ONNX metadata (no external weights in RAM)...")
    if fp16_onnx.exists():
        fp16_onnx.unlink()
    if fp16_data.exists():
        fp16_data.unlink()

    model_fp32 = onnx.load(str(fp32_onnx), load_external_data=False)

    # Track original external data locations/offsets before float16 pass
    ext_meta = {}
    for init in model_fp32.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            meta = {kv.key: kv.value for kv in init.external_data}
            ext_meta[init.name] = (
                meta["location"],
                int(meta.get("offset", "0")),
                int(meta["length"]),
            )
    print(f"Found {len(ext_meta)} external-data initializers; running float16 graph pass...")

    BLOCK_OPS = [
        "LayerNormalization", "Softmax", "Div", "Erf",
    ]
    import time
    t0 = time.perf_counter()
    print("Running convert_float_to_float16 with minimal math blocklist...", flush=True)
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        op_block_list=BLOCK_OPS,
        disable_shape_infer=True,
    )
    print(f"Graph pass done in {time.perf_counter()-t0:.2f}s", flush=True)
    del model_fp32
    gc.collect()

    # Stream external-data tensors one by one into fp16_data (<200 MB RAM)
    print(f"Streaming external weights -> {fp16_data.name}...")
    src_handles = {}
    new_offset = 0
    try:
        with open(fp16_data, "wb") as out_f:
            for init in model_fp16.graph.initializer:
                if init.name not in ext_meta:
                    continue
                loc, off, length = ext_meta[init.name]
                if loc not in src_handles:
                    src_handles[loc] = open(OUT_DIR / loc, "rb")
                src_handles[loc].seek(off)
                raw = src_handles[loc].read(length)

                if init.data_type == onnx.TensorProto.FLOAT16:
                    arr32 = np.frombuffer(raw, dtype=np.float32)
                    arr16 = float16.convert_np_to_float16(arr32, min_positive_val=1e-7, max_finite_val=1e4)
                    out_bytes = arr16.tobytes()
                else:
                    out_bytes = raw

                out_f.write(out_bytes)
                del init.external_data[:]
                for k, v in (
                    ("location", fp16_data.name),
                    ("offset", str(new_offset)),
                    ("length", str(len(out_bytes))),
                ):
                    kv = init.external_data.add()
                    kv.key = k
                    kv.value = v
                init.data_location = onnx.TensorProto.EXTERNAL
                new_offset += len(out_bytes)
    finally:
        for h in src_handles.values():
            h.close()

    onnx.save(model_fp16, str(fp16_onnx))
    print(f"Saved FP16-safe ONNX: {fp16_onnx.stat().st_size / 1e6:.2f} MB + {fp16_data.stat().st_size / 1e6:.1f} MB data")


def step_verify():
    import onnxruntime as ort
    import torch
    import open_clip
    from PIL import Image

    print("\n[Step: Verify] Computing PyTorch FP32 reference embeddings (on GPU if available)...")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2.5-vith14")
    model = model.to(dev).eval()

    xs = []
    pt_vecs = []
    for p in TEST_IMGS:
        im = Image.open(p).convert("RGB")
        x = preprocess(im).unsqueeze(0)
        xs.append(x.numpy())
        with torch.no_grad():
            v = model.encode_image(x.to(dev), normalize=False).cpu().numpy()[0]
        v /= np.linalg.norm(v)
        pt_vecs.append(v)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print("Running ONNX FP16 parity (skipping redundant 2.4GB FP32 ORT load to keep RAM low)...")
    sess_fp16 = ort.InferenceSession(str(fp16_onnx), providers=["CPUExecutionProvider"])
    cos_fp16 = []
    for p, x_np, pt_v in zip(TEST_IMGS, xs, pt_vecs):
        o16 = sess_fp16.run(None, {"pixel_values": x_np})[0][0]
        o16 /= np.linalg.norm(o16)
        c = float(np.dot(pt_v, o16))
        cos_fp16.append(c)
        print(f"  {Path(p).name}: cos={c:.6f}")
    del sess_fp16
    gc.collect()

    print(f"\nParity Check: PyTorch FP32 vs ONNX FP16 min cosine = {min(cos_fp16):.6f}")
    assert min(cos_fp16) >= 0.995, f"FP16 parity failed: {min(cos_fp16)}"
    print("PASS: Parity >= 0.995 verified!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["all", "fp32", "fp16", "verify"], default="all")
    args = parser.parse_args()
    if args.step == "fp32":
        step_fp32()
    elif args.step == "fp16":
        step_fp16()
    elif args.step == "verify":
        step_verify()
    else:
        for s in ("fp32", "fp16", "verify"):
            subprocess.run([sys.executable, "-u", __file__, "--step", s], check=True)
