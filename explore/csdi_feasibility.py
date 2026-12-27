"""R14 (c): CSDI feasibility on the union tag space of each fleet (memory and time of one training epoch).
Shapes follow the fleet-trained SAITS recipe of U10 (200 crops of 256 min per source vessel); values are
synthetic because only memory and time are measured.

    python -m explore.csdi_feasibility
"""
import json
import time

import numpy as np
import torch
from pypots.imputation import CSDI

RESULT = {}
for fleet, (n_feat, n_src) in {"Gamma": (int(__import__("sys").argv[1]), 2), "Beta": (int(__import__("sys").argv[2]), 4)}.items():
    X = np.random.randn(200 * n_src, 256, n_feat).astype(np.float32)
    X[np.random.rand(*X.shape) < 0.1] = np.nan
    torch.cuda.reset_peak_memory_stats()
    m = CSDI(n_steps=256, n_features=n_feat, n_layers=4, n_heads=8, n_channels=64, d_time_embedding=128,
             d_feature_embedding=16, d_diffusion_embedding=128, n_diffusion_steps=50, batch_size=int(__import__("os").environ.get("CSDI_BATCH", "8")), epochs=1,
             device="cuda", verbose=False)
    t = time.time()
    try:
        m.fit({"X": X})
        RESULT[fleet] = {"features": n_feat, "samples": len(X), "epoch_s": round(time.time() - t, 1),
                         "peak_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "ok": True}
    except Exception as e:  # noqa: BLE001
        RESULT[fleet] = {"features": n_feat, "samples": len(X), "error": str(e)[:300], "ok": False,
                         "peak_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    print(json.dumps(RESULT[fleet]), flush=True)
    del m; torch.cuda.empty_cache()
print(json.dumps(RESULT))
