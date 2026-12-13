"""Run the cells in one namespace and write a Jupyter notebook with all outputs embedded."""
import sys, io, json, base64, traceback, time, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import CELLS
PROJECT = sys.argv[1]; OUTFILE = sys.argv[2]
os.chdir(PROJECT)
current = []
class Writer(io.TextIOBase):
    def write(self, s):
        if not s: return 0
        if current and current[-1].get("output_type") == "stream":
            current[-1]["text"].append(s)
        else:
            current.append({"output_type": "stream", "name": "stdout", "text": [s]})
        return len(s)
def display(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        d = obj.to_frame() if isinstance(obj, pd.Series) else obj
        current.append({"output_type": "display_data", "metadata": {},
                        "data": {"text/html": d.to_html(), "text/plain": d.to_string()}})
    else:
        current.append({"output_type": "display_data", "metadata": {}, "data": {"text/plain": repr(obj)}})
def show(*a, **k):
    for num in plt.get_fignums():
        buf = io.BytesIO(); plt.figure(num).savefig(buf, format="png", bbox_inches="tight", dpi=100)
        current.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": "<Figure>"}})
    plt.close("all")
plt.show = show
ns = {"display": display, "__name__": "__main__"}
nb_cells, count, real_stdout = [], 0, sys.stdout
for kind, src in CELLS:
    lines = src.splitlines(True)
    if kind == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines}); continue
    count += 1; current = []
    t = time.time(); sys.stdout = Writer()
    try:
        exec(compile(src, f"<cell {count}>", "exec"), ns)
        ok = True
    except Exception as e:
        tb = traceback.format_exc()
        current.append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e), "traceback": tb.splitlines()})
        ok = False
    finally:
        sys.stdout = real_stdout
    for o in current:
        if o["output_type"] == "stream":
            o["text"] = "".join(o["text"]).splitlines(True)
    nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "outputs": current, "source": lines})
    print(f"cell {count}: {'ok' if ok else 'ERROR'} ({time.time()-t:.1f}s)", flush=True)
    if not ok:
        print(tb); break
nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(OUTFILE, "w"), indent=1)
print("WROTE", OUTFILE)
