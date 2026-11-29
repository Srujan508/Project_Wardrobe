"""Export a 3D map of the model's compatibility space for the landing page's hero.

    venv\\Scripts\\python -m scripts.export_space --outfits 650

Takes real held-out TEST outfits, projects every item with the trained Model A (the
128-number compatibility space), and reduces it to 3D with t-SNE, which keeps local
neighbourhoods: pieces worn together stay close. Writes app/static/data/space.json
(coordinates, category per point, and which points form each outfit).
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd

from src.data.polyvore import load_outfits
from src.inference import CompatScorer
from src.utils import ROOT, load_config, project_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--outfits", type=int, default=650)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    cfg = load_config()
    rng = random.Random(args.seed)

    proc = project_path(cfg["paths"]["processed"])
    ids = (proc / "embedding_ids.txt").read_text().split()
    row = {iid: i for i, iid in enumerate(ids)}
    emb = np.load(proc / "embeddings.npy", mmap_mode="r")
    cat = pd.read_csv(proc / "items.csv", dtype={"item_id": str}).set_index("item_id")["category"].to_dict()

    outfits = [o for o in load_outfits("test", cfg)
               if 3 <= len(o["items"]) <= 7 and all(it["item_id"] in row for it in o["items"])]
    outfits = rng.sample(outfits, args.outfits)
    items: list[str] = []
    index: dict[str, int] = {}
    groups = []
    for o in outfits:
        g = []
        for it in o["items"]:
            iid = it["item_id"]
            if iid not in index:
                index[iid] = len(items)
                items.append(iid)
            g.append(index[iid])
        groups.append(g)

    scorer = CompatScorer(args.model or cfg["app"]["model"], cfg)
    Z = scorer.project(np.stack([emb[row[i]] for i in items]), [cat[i] for i in items]).cpu().numpy()

    from sklearn.manifold import TSNE
    P = TSNE(n_components=3, perplexity=30, init="pca", random_state=args.seed, metric="cosine").fit_transform(Z)
    P -= P.mean(0)
    P /= np.percentile(np.linalg.norm(P, axis=1), 97)

    # does the 3D map keep outfit pieces together? (reported, and shown in the page caption)
    within = np.mean([np.linalg.norm(P[a] - P[b]) for g in groups for a in g for b in g if a < b])
    rand = np.mean([np.linalg.norm(P[a] - P[b]) for a, b in
                    (rng.sample(range(len(P)), 2) for _ in range(20000))])
    cats = sorted(set(cat[i] for i in items))
    out = {
        "categories": cats,
        "points": [round(float(v), 3) for v in P.ravel()],
        "category": [cats.index(cat[i]) for i in items],
        "outfits": groups,
        "meta": {"model": scorer.name, "split": "test", "items": len(items), "outfits": len(groups),
                 "within_outfit_distance": round(float(within), 3), "random_pair_distance": round(float(rand), 3)},
    }
    dest = ROOT / "app" / "static" / "data" / "space.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps(out["meta"]), f"| {dest.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
