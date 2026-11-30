"""把多份 eval_full.csv 汇总成带置信区间的对比表（纯 stdlib，无需 GPU）。

用法：
  python -m scripts.compare_runs runs/cloud/unet512_long/eval_test/eval_full.csv \
      runs/cloud/segformer512_bs16/eval_test/eval_full.csv --out runs/compare/eval_ci.md

第一份 CSV 作为配对基线；影像集合不同的 CSV 会被标记（如 val 与 test 不可直接比）。
"""
import argparse
import csv
import math
import statistics as st
from pathlib import Path

T975 = {24: 2.064, 22: 2.074, 48: 2.011}     # 双侧 95% t 临界值（n-1）


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["image"]: float(r["iou"]) for r in csv.DictReader(f)}


def ci95(vals):
    n = len(vals)
    se = st.stdev(vals) / math.sqrt(n)
    t = T975.get(n - 1, 1.96)
    return se, t * se


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    runs = []
    for c in args.csv:
        p = Path(c)
        if p.parent.name == "eval_test":
            name = p.parent.parent.name
        elif p.stem == "eval_full":
            name = p.parent.name
        else:
            name = f"{p.parent.name}:{p.stem}"
        runs.append((name, load(c), c))
    base_name, base, _ = runs[0]
    lines = ["| run | n | mean IoU | sd | 95% CI | paired diff vs base | 95% CI |",
             "|---|---|---|---|---|---|---|"]
    for name, d, path in runs:
        v = list(d.values())
        se, half = ci95(v)
        if set(d) == set(base):
            dif = [d[k] - base[k] for k in base]
            dse, dhalf = ci95(dif)
            diff = f"{st.mean(dif):+.4f}"
            dci = f"[{st.mean(dif) - dhalf:+.4f}, {st.mean(dif) + dhalf:+.4f}]"
        else:
            diff, dci = "-", "- (different image set)"
        lines.append(f"| {name} | {len(v)} | {st.mean(v):.4f} | {st.stdev(v):.4f} | "
                     f"+-{half:.4f} | {diff} | {dci} |")
    lines += ["", f"Base: {base_name}; CI = two-sided 95% t. Paired diff CI crossing 0 = not significant."]
    text = "\n".join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
