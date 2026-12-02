"""eval_retrieval.py —— 对比两种 embedding 的检索效果

只测检索，不调大模型：快、确定、可重复。embedding 升级的收益全在这一步体现。

跑法：
    python eval/eval_retrieval.py

输出：
    两个模型 × 7 条问题 的 recall@k、命中位次、耗时对照表
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 本机 TEMP 目录不可写，显式指定一个可用的临时目录 + 模型缓存目录
_TMP = ROOT / ".tmp"
_CACHE = ROOT / ".models_cache"
_TMP.mkdir(parents=True, exist_ok=True)
_CACHE.mkdir(parents=True, exist_ok=True)
for _k in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_k] = str(_TMP)
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(_CACHE))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import doc_parser
import vector_store as V

CORPUS = ROOT / "corpus"
TESTSET = Path(__file__).resolve().parent / "testset.json"

MODELS = [
    ("all-MiniLM-L6-v2（原版，英文）", "sentence-transformers/all-MiniLM-L6-v2"),
    ("bge-small-zh-v1.5（中文升级）", "BAAI/bge-small-zh-v1.5"),
]

TOP_K = 5   # 一次取 5 条，同时算 recall@3 和 recall@5


def build_store(source_kind="main"):
    store = V.MemoryVectorStore()
    for f in sorted(CORPUS.glob("*.md")):
        n = store.add_file(str(f), source=source_kind)
        print(f"    {f.name:<24} {n:>3} 块")
    return store


def run_model(label, model_name):
    os.environ["EMBED_MODEL"] = model_name
    V._model = None                      # 重置单例，换模型
    print(f"\n{'=' * 78}\n模型：{label}\n{'=' * 78}")

    t0 = time.perf_counter()
    store = build_store()
    build_sec = time.perf_counter() - t0

    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    rows, hits_total, perfect = [], 0, 0
    latencies = []

    for t in tests:
        t1 = time.perf_counter()
        results = store.query(t["question"], top_k=TOP_K)
        latencies.append((time.perf_counter() - t1) * 1000)

        joined = "\n".join(r[0] for r in results)
        joined3 = "\n".join(r[0] for r in results[:3])

        def _recall(block):
            miss = [a for a in t["must_contain"] if a not in block]
            return (len(t["must_contain"]) - len(miss)) / len(t["must_contain"]), miss

        recall, missing = _recall(joined)      # recall@5
        recall3, _ = _recall(joined3)          # recall@3

        # 首次命中第几名
        rank = None
        for i, (text, meta, dist) in enumerate(results, 1):
            if any(a in text for a in t["must_contain"]):
                rank = i
                break

        rows.append({"id": t["id"], "recall": recall, "recall3": recall3,
                     "rank": rank, "missing": missing})
        hits_total += recall
        if not missing:
            perfect += 1

        flag = "OK  " if not missing else "MISS"
        r = f"#{rank}" if rank else "-"
        print(f"  [{flag}] {t['id']}  recall={recall:.0%} 首命中={r:<2} {t['question'][:30]}")

    store.close()
    avg = hits_total / len(tests)
    avg3 = sum(r["recall3"] for r in rows) / len(rows)
    perfect3 = sum(1 for r in rows if r["recall3"] == 1.0)
    print(f"\n  recall@3 {avg3:.0%}（全中 {perfect3}/{len(tests)}）· "
          f"recall@5 {avg:.0%}（全中 {perfect}/{len(tests)}）· "
          f"建库 {build_sec:.1f}s · 检索中位 {statistics.median(latencies):.0f} ms")
    return {"label": label, "avg": avg, "avg3": avg3, "perfect": perfect,
            "perfect3": perfect3, "n": len(tests),
            "build": build_sec, "lat": statistics.median(latencies), "rows": rows}


def main():
    print("语料：技术文档 3 份（中文），分块 500/50")
    out = []
    for label, name in MODELS:
        out.append(run_model(label, name))

    print("\n" + "=" * 78)
    print("对比结果")
    print("=" * 78)
    print(f"{'模型':<30}{'recall@3':>10}{'recall@5':>10}{'建库':>8}{'检索':>8}")
    print("-" * 78)
    for r in out:
        print(f"{r['label']:<30}{r['avg3']:>9.0%}{r['avg']:>10.0%}"
              f"{r['build']:>7.1f}s{r['lat']:>6.0f}ms")

    base, new = out[0], out[1]
    print("-" * 78)
    print(f"recall@3 变化：{base['avg3']:.0%} → {new['avg3']:.0%}"
          f"（{(new['avg3'] - base['avg3']) * 100:+.0f} 个百分点）")
    print(f"recall@5 变化：{base['avg']:.0%} → {new['avg']:.0%}"
          f"（{(new['avg'] - base['avg']) * 100:+.0f} 个百分点）")

    # 逐题差异
    print("\n逐题对比（q 编号：原模型 → 新模型）：")
    for b, n in zip(base["rows"], new["rows"]):
        mark = "" if b["recall3"] == n["recall3"] else "  ←"
        print(f"  {b['id']:<4} {b['recall3']:>4.0%} → {n['recall3']:>4.0%}"
              f"   (top5: {b['recall']:>4.0%} → {n['recall']:>4.0%}){mark}")


if __name__ == "__main__":
    main()