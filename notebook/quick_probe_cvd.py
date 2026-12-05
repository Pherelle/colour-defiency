# Quick check before the meeting: do the monochromat networks recover when they get GREY images?
# Uses the features already saved by notebook 16 (features_layers_v2/cvdinput). 5-fold CV for speed.
# Run in a terminal while notebook 16 continues:   python quick_probe_cvd.py
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_DIR = Path(r"C:\Users\clair\Desktop\programm\colour-defiency")
FEAT_DIR = PROJECT_DIR / "features_layers_v2" / "cvdinput"
OUT = PROJECT_DIR / "results" / "layerwise_v2" / "quick_probe_cvdinput.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Earlier results with COLOUR input (notebooks 04/05/15), same readout, for comparison
OLD = {("imagenet_vit_b16", "b12_cls"): {"trichromat": 0.546, "monochromat": 0.438},
       ("imagenet_resnet50", "layer4"): {"trichromat": 0.526, "monochromat": 0.525},
       ("clip_RN50", "emb"): {"trichromat": 0.534, "monochromat": 0.540},
       ("clip_ViT-B-16", "emb"): {"trichromat": 0.560, "monochromat": 0.490}}
ORDER = [("imagenet_vit_b16", ["b12_cls", "fc"]), ("clip_ViT-B-16", ["emb"]),
         ("imagenet_resnet50", ["layer4", "fc"]), ("clip_RN50", ["emb"])]

def probe(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")
    return (proba.argmax(1) == y).mean(), proba[np.arange(len(y)), y].mean()

lines = ["network,readout,condition,accuracy_grey_input,confidence,accuracy_colour_input_before"]
print(f"{'network':18s} {'readout':8s} {'condition':12s} {'grey/own input':>14s} {'colour input (before)':>22s}", flush=True)
for net, readouts in ORDER:
    for cond in ["trichromat", "monochromat"]:
        f = FEAT_DIR / f"{net}__{cond}.npz"
        if not f.exists():
            print(f"{net:18s} {cond:12s} not extracted yet, skipped", flush=True); continue
        d = np.load(f)
        for r in readouts:
            acc, conf = probe(d[r].astype(np.float32), d["y"])
            old = OLD.get((net, r), {}).get(cond, "")
            print(f"{net:18s} {r:8s} {cond:12s} {acc:14.3f} {str(old):>22s}", flush=True)
            lines.append(f"{net},{r},{cond},{acc:.3f},{conf:.3f},{old}")
            OUT.write_text("\n".join(lines))
print("saved", OUT)
