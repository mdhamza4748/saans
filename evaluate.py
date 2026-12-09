"""
Saans - evaluation script (Streamlit ke baghair chalti hai).

Pehli baar (model chalata hai, scores scores_eval.csv mein save karta hai):
  python evaluate.py --normal chest_xray/test/NORMAL --abnormal chest_xray/test/PNEUMONIA --n 100

Dobara (model dobara nahi chalta, sirf CSV se thresholds tune):
  python evaluate.py --reuse

CLAHE ke saath test:
  python evaluate.py --normal ... --abnormal ... --n 100 --clahe

NOTE: RED_RULES / YELLOW_RULES / UNCERTAIN_LOW app.py wale hi rakhein (copy-paste sync).
"""
import argparse
import csv
import glob
import os
import random

import cv2
import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image

CSV_PATH = "scores_eval.csv"
IGNORE = {"Fracture", "Hernia", "Enlarged Cardiomediastinum"}
QUALITY = {"min_size": 256, "blur_reject": 40.0, "blur_warn": 90.0, "dark": 40.0, "bright": 220.0}

RED_RULES = {"Pneumothorax": 0.75, "Mass": 0.75, "Effusion": 0.80, "Nodule": 0.75}
YELLOW_RULES = {"Pneumonia": 0.60, "Consolidation": 0.65, "Edema": 0.65,
                "Cardiomegaly": 0.70, "Lung Opacity": 0.70, "Infiltration": 0.70,
                "Atelectasis": 0.75, "Fibrosis": 0.75, "Emphysema": 0.75,
                "Pleural_Thickening": 0.75}
UNCERTAIN_LOW = 0.60
UNC = {}  # per-class override, jaise {"Mass": 0.9} (--unc se bhi set hota hai)
LEVELS = ["GREEN", "YELLOW", "RED"]


# ------------------------------------------------------------ images + model
def load_gray(path):
    return np.array(Image.open(path).convert("L"))


def quality_status(gray):
    h, w = gray.shape
    if h < QUALITY["min_size"] or w < QUALITY["min_size"]:
        return "reject"
    small = cv2.resize(gray, (512, 512))
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    return "reject" if blur < QUALITY["blur_reject"] else "ok"


def prep(gray, clahe):
    h, w = gray.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    g = cv2.resize(gray[y0:y0 + s, x0:x0 + s], (224, 224), interpolation=cv2.INTER_AREA)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return g


def list_images(folder, n, seed=0):
    files = sorted(f for ext in ("jpg", "jpeg", "png")
                   for f in glob.glob(os.path.join(folder, f"*.{ext}")))
    if not files:
        raise SystemExit(f"Koi image nahi mili: {folder}")
    random.Random(seed).shuffle(files)
    return files[:n]


def compute(args):
    model = xrv.models.DenseNet(weights="densenet121-res224-all").eval()
    names = [p for p in model.pathologies if p and p not in IGNORE]
    jobs = [(f, "NORMAL") for f in list_images(args.normal, args.n, args.seed)] + \
           [(f, "ABNORMAL") for f in list_images(args.abnormal, args.n, args.seed)]
    rows, rejected = [], {"NORMAL": 0, "ABNORMAL": 0}
    for i, (path, label) in enumerate(jobs, 1):
        gray = load_gray(path)
        if quality_status(gray) == "reject":
            rejected[label] += 1
            continue
        norm = xrv.datasets.normalize(prep(gray, args.clahe).astype(np.float32), 255)
        x = torch.from_numpy(norm[None, None, ...]).float()
        with torch.no_grad():
            out = model(x)[0].numpy()
        sc = {p: float(s) for p, s in zip(model.pathologies, out) if p and p not in IGNORE}
        rows.append({"file": os.path.basename(path), "label": label, **sc})
        if i % 20 == 0:
            print(f"  {i}/{len(jobs)} images ho gayi...")
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label"] + names)
        w.writeheader()
        w.writerows(rows)
    print(f"Scores save: {CSV_PATH}  | quality se reject: {rejected}")
    return rows


def load_rows():
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("file", "label"):
                r[k] = float(r[k])
    return rows


# ------------------------------------------------------------ triage + report
def triage(sc, shift=0.0):
    """Same rules as app.py. shift sab thresholds ko ek saath upar/neeche karta hai (sweep ke liye)."""
    for p, t in RED_RULES.items():
        if sc.get(p, 0) >= t + shift:
            return "RED"
    for p, t in RED_RULES.items():
        if UNC.get(p, UNCERTAIN_LOW) + shift <= sc.get(p, 0) < t + shift:
            return "YELLOW"
    for p, t in YELLOW_RULES.items():
        if sc.get(p, 0) >= t + shift:
            return "YELLOW"
    return "GREEN"


def confusion(rows, shift):
    m = {"NORMAL": {l: 0 for l in LEVELS}, "ABNORMAL": {l: 0 for l in LEVELS}}
    for r in rows:
        m[r["label"]][triage(r, shift)] += 1
    return m


def rates(m):
    n_norm, n_abn = sum(m["NORMAL"].values()), sum(m["ABNORMAL"].values())
    spec = m["NORMAL"]["GREEN"] / n_norm if n_norm else float("nan")
    sens = (n_abn - m["ABNORMAL"]["GREEN"]) / n_abn if n_abn else float("nan")
    return sens, spec, n_norm, n_abn


def report(rows, shift=0.0):
    m = confusion(rows, shift)
    sens, spec, n_norm, n_abn = rates(m)
    print(f"\n=== Triage confusion matrix (shift={shift:+.2f}) ===")
    print(f"{'truth \\ AI':<12}" + "".join(f"{l:>8}" for l in LEVELS) + f"{'total':>8}")
    for t in ("NORMAL", "ABNORMAL"):
        print(f"{t:<12}" + "".join(f"{m[t][l]:>8}" for l in LEVELS) + f"{sum(m[t].values()):>8}")
    print(f"Normal jo GREEN aaye (specificity): {m['NORMAL']['GREEN']}/{n_norm} = {spec:.0%}")
    print(f"Abnormal jo GALAT GREEN aaye:       {m['ABNORMAL']['GREEN']}/{n_abn}")
    print(f"Abnormal jo GREEN nahi aaye (sensitivity): {sens:.0%}")


def sweep(rows):
    print("\n=== Threshold sweep (sab thresholds ko shift karke) ===")
    print(f"{'shift':>6} {'sens':>6} {'spec':>6} {'abn->GREEN':>11} {'norm->GREEN':>12}")
    for shift in [round(i * 0.01, 2) for i in range(-10, 6)]:
        m = confusion(rows, shift)
        sens, spec, n_norm, n_abn = rates(m)
        print(f"{shift:>+6.2f} {sens:>6.0%} {spec:>6.0%} "
              f"{m['ABNORMAL']['GREEN']:>5}/{n_abn:<5} {m['NORMAL']['GREEN']:>6}/{n_norm:<5}")


def triggers(sc, shift=0.0):
    t = [p for p, th in {**RED_RULES, **YELLOW_RULES}.items() if sc.get(p, 0) >= th + shift]
    t += [p for p, th in RED_RULES.items() if UNC.get(p, UNCERTAIN_LOW) + shift <= sc.get(p, 0) < th + shift]
    return t


def why(rows, shift=0.0):
    from collections import Counter
    c = Counter(p for r in rows if r["label"] == "NORMAL" for p in set(triggers(r, shift)))
    print(f"\nNormal images ko non-GREEN kis finding ne banaya (shift={shift:+.2f}):")
    for p, n in c.most_common():
        print(f"  {p}: {n} images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal")
    ap.add_argument("--abnormal")
    ap.add_argument("--n", type=int, default=100, help="har class se kitni images")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="alag images chunne ke liye")
    ap.add_argument("--shift", type=float, default=0.0, help="report/why ke liye threshold shift")
    ap.add_argument("--reuse", action="store_true", help="scores_eval.csv use karo")
    ap.add_argument("--unc", default="", help='jaise "Mass=0.9,Nodule=0.9" (0.9 = uncertain zone band)')
    args = ap.parse_args()
    for kv in filter(None, args.unc.split(",")):
        k, v = kv.split("=")
        UNC[k.strip()] = float(v)

    if args.reuse:
        rows = load_rows()
    else:
        if not (args.normal and args.abnormal):
            raise SystemExit("--normal aur --abnormal folders dein (ya --reuse)")
        rows = compute(args)
    report(rows, args.shift)
    sweep(rows)
    why(rows, args.shift)
    print("\nYaad rakhein: yeh numbers sirf is dataset aur is sample par measure hue hain.")


if __name__ == "__main__":
    main()
