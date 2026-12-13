"""One-time conversion: parquet -> one .npy file per column (readable without pyarrow).
Run on the Mac with anaconda:  ~/anaconda3/bin/python scripts/convert_parquet_to_npy.py
"""
import json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [f for f in ["yellow_final_2023_2024.parquet", "baseline_predictions_2024.parquet", "hvfhv_final_2023_2024.parquet"]
         if os.path.exists(os.path.join(HERE, f))]

def convert(fname):
    src = os.path.join(HERE, fname)
    out = os.path.join(HERE, "npy", fname.replace(".parquet", ""))
    os.makedirs(out, exist_ok=True)
    t = time.time()
    df = pd.read_parquet(src)
    meta = {"n_rows": len(df), "columns": {}}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            arr = s.values.astype("datetime64[ns]").astype("int64"); kind = "datetime_ns"
        elif pd.api.types.is_bool_dtype(s):
            arr = s.astype("uint8").values; kind = "bool"
        elif pd.api.types.is_numeric_dtype(s):
            arr = s.astype("float64").values; kind = str(s.dtype)
        else:
            cat = s.astype("category")
            arr = cat.cat.codes.values.astype("int16"); kind = "category"
            meta["columns"][c + "__categories"] = [str(x) for x in cat.cat.categories]
        np.save(os.path.join(out, c + ".npy"), arr, allow_pickle=False)
        meta["columns"][c] = kind
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"OK {fname}: {df.shape} -> {out}  ({time.time()-t:.1f}s)")

if __name__ == "__main__":
    for f in FILES:
        if os.path.isdir(os.path.join(HERE, "npy", f.replace(".parquet", ""))) and f != "hvfhv_final_2023_2024.parquet":
            print("already converted:", f); continue
        convert(f)
    print("DONE")
