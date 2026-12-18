"""
show_error.py - Captures the full UnsupportedOperatorError message
"""
import torch
import torch.nn as nn
import open_clip

model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model.eval()

class Wrapper(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.encode_image(x, normalize=False)

wrapper = Wrapper(model).eval()
d1 = torch.zeros(1, 3, 224, 224)

print("Tracing...")
with torch.no_grad():
    traced = torch.jit.trace(wrapper, d1, strict=False)

print("Exporting opset=18...")
try:
    torch.onnx.export(
        traced, d1, "/tmp/test.onnx",
        input_names=["pixel_values"],
        output_names=["image_embedding"],
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
    )
    print("SUCCESS!")
except Exception as e:
    print(f"\nFULL ERROR:\n{type(e).__name__}: {e}")
