"""Export UVDoc (https://github.com/tanguymagne/UVDoc, MIT) to ONNX, 2D grid head only.

Usage: python -I export_onnx.py <UVDoc checkout at 4c9b82b537057aff2526e6dd118a847cdd072e82> <out.onnx>
Requires torch and onnx. Input: 1x3x712x488 RGB float in [0,1] (height 712, width 488).
Output "grid": 1x2x45x31, normalized backward-mapping coordinates (align_corners=True) of the input page.
"""
import importlib.util
import os
import sys

import torch

src, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("uvdoc_model", os.path.join(src, "model.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
net = mod.UVDocnet(32)
sd = torch.load(os.path.join(src, "model", "best_model.pkl"), map_location="cpu", weights_only=True)
net.load_state_dict(sd["model_state"])
net.eval()


class GridOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, im):
        return self.m(im)[0]


x0 = torch.zeros(1, 3, 712, 488)
torch.onnx.export(GridOnly(net).eval(), x0, out, input_names=["image"], output_names=["grid"],
                  opset_version=17, dynamo=False)
print("wrote", out)
