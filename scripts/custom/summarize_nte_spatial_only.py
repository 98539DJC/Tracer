"""Summarize caption scores and path lengths from the spatial-only short run."""

import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = sys.argv[2]
steps = (0, 10, 25, 50, 75, 100)
metrics = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")
scores = []
for step in steps:
    raw = json.loads((root / "score" / f"{run}-{step}_test.json").read_text())
    scores.append({"step": step, **{key: raw[key] * 100 for key in metrics}})
peak = max(scores, key=lambda point: point["CIDEr"])
summary = {"run": run, "split": "MSVD Test", "cache": "feat16", "scale": "x100",
           "checkpoint_count": len(scores), "CIDEr_peak": peak, "scores": scores}
(root / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"Peak CIDEr {peak['CIDEr']:.2f} at step {peak['step']}")

parts = [json.loads(path.read_text()) for path in sorted((root / 'logs').glob('spatial_path_lengths_chunk*.json'))]
if len(parts) != 2:
    raise RuntimeError("Expected path statistics from both test shards")
counts = [sum(items) for items in zip(*(part["counts"] for part in parts), strict=True)]
videos = sum(part["videos"] for part in parts)
slots = sum(counts)
expected = videos * 16 * 27 * 27
if slots != expected:
    raise RuntimeError(f"Expected {expected} spatial slots, recorded {slots}")
report = {
    "videos": videos, "total_slots": slots, "empty_paths": counts[0],
    "single_patch_paths": counts[1], "multi_patch_fraction": sum(counts[2:]) / slots,
    "mean_patches": sum(i * count for i, count in enumerate(counts)) / slots,
    "counts_by_path_length": counts
}
(root / "path_length_summary.json").write_text(json.dumps(report, indent=2) + '\n')
