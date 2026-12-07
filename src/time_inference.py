# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""Inference time of model C: one microstructure = 26 strain increments of 256 x 256,
network + Nye operator, in chunks of --chunk fields (default 26), after warm-up.
Random inputs (timing only).
Usage (on a GPU node): python time_inference.py --run $S/results_C/lam1/hybrid_seed1 [--repeat 20]"""
import argparse
import os
import time

import torch

from train import CNNModel, OperatorModel
from train_theta import nye_rho_torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--steps", type=int, default=26)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--chunk", type=int, default=26, help="fields per forward pass (lower it if out of memory)")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(os.path.join(a.run, "best_model.pth"), map_location="cpu", weights_only=False)
r = ck["args"]
n_scalar = 4 if r.get("load_input") else 2
cin = n_scalar + 9 + 1
if r["model"] == "cnn":
    model = CNNModel(cin=cin, cout=3)
else:
    model = OperatorModel(cin=cin, cout=3, modes=r["modes"], width=r["width"], n_layers=r["layers"],
                          use_local=(r["model"] == "hybrid"), use_grid=not r.get("no_grid", False),
                          film=r.get("film", False), dropout=r.get("dropout", 0.0), n_scalar=n_scalar)
model.load_state_dict(ck["state_dict"])
model = model.to(dev).eval()
x = torch.randn(a.steps, cin, a.size, a.size, device=dev)


def run():
    with torch.no_grad():
        return [nye_rho_torch(model(x[i:i + a.chunk])) for i in range(0, a.steps, a.chunk)]


for _ in range(3):
    run()
if dev.type == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(a.repeat):
    run()
if dev.type == "cuda":
    torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / a.repeat
name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
print(f"{r['model']}: {dt:.3f} s per microstructure ({a.steps} increments, {a.size}x{a.size}), "
      f"{1e3 * dt / a.steps:.1f} ms per field, chunk {a.chunk}, device {name}")
