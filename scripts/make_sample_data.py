
import pandas as pd
import numpy as np
from pathlib import Path

out = Path("data/sample_edges.csv")
out.parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(7)
n = 5000
df = pd.DataFrame({
    "src_id": rng.integers(1, 3000, size=n),
    "dst_id": rng.integers(1, 3000, size=n),
    "amount": rng.lognormal(mean=3.5, sigma=1.0, size=n),
    "channel": rng.choice(["bank", "crypto", "cash"], size=n, replace=True),
    "label": rng.integers(0, 2, size=n),
})
df.to_csv(out, index=False)
print("Wrote", out, df.shape)
