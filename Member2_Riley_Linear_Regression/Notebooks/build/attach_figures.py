"""After executing the notebook: copy 5 key figures into the executive-summary markdown cell as attachments
(so the summary at the top shows them without re-running). Usage: python attach_figures.py Member2_Linear_Regression.ipynb"""
import json, sys
FIGS = [("evolution.png", 'by model version")'), ("calibration.png", "MAE calibration: choosing the threshold on CV"),
        ("outage.png", "Daily city-wide pickups, mid-Aug to mid-Oct 2023"), ("demand.png", 'EVAL["demand_level"] = pd.cut('),
        ("walkforward.png", "Monthly MAE in 2024")]
p = sys.argv[1]; nb = json.load(open(p))
att = {}
for name, token in FIGS:
    for c in nb["cells"]:
        if c["cell_type"] == "code" and token in "".join(c["source"]):
            imgs = [o["data"]["image/png"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
            if imgs:
                att[name] = {"image/png": imgs[0] if isinstance(imgs[0], str) else "".join(imgs[0])}
            break
summ = [c for c in nb["cells"] if c["cell_type"] == "markdown" and "".join(c["source"]).lstrip().startswith("## Executive summary")]
assert len(summ) == 1, "executive summary cell not found"
summ[0]["attachments"] = att
json.dump(nb, open(p, "w"), indent=1)
print("attached:", sorted(att))
