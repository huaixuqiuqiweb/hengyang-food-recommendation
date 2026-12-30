# -*- coding: utf-8 -*-
"""
一键复现全流程
==============
前置：data/processed/food_dataset.json 已由采集+提取阶段产出；本地 Ollama 服务已启动
      （OLLAMA_MODELS=D:/OllamaModels，程序 D:/Ollama/ollama.exe serve）。

用法：python code/run_all.py
      python code/run_all.py --skip-experiment   # 跳过耗时较长的对照实验
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT

STEPS = [
    ("口味匹配与打分", "match.py"),
    ("个性化店铺口味匹配与打分（本轮主交付）", "taste_match.py"),
    ("权重与阈值可调性验证", "rule_sensitivity.py"),
    ("只读版个性化口味匹配与打分（地图与文化介绍的新数据源）", "personal_match.py"),
    ("对照实验", "experiment.py"),
    ("可视化美食地图", "map_viz.py"),
    ("多模态美食文化介绍", "culture.py"),
    ("参考文献汇编", "references.py"),
    ("交付自检", "verify_delivery.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-experiment", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    for name, script in STEPS:
        if a.skip_experiment and script == "experiment.py":
            print(f"[run_all] 跳过 {name}")
            continue
        print(f"\n===== {name} ({script}) =====")
        r = subprocess.run([sys.executable, str(ROOT / "code" / script)],
                           cwd=str(ROOT), capture_output=False)
        if r.returncode != 0:
            print(f"[run_all] {name} 失败，退出码 {r.returncode}，终止")
            sys.exit(r.returncode)
    print(f"\n[run_all] 全部完成，耗时 {time.time() - t0:.1f}s")
    print("交付物：")
    for p in ["data/processed/food_dataset.json", "output/match_result.md",
              "output/taste_match_result.md", "output/personal_match_result.md",
              "reports/口味匹配打分流程说明.md",
              "reports/规则敏感性验证.md", "output/美食地图.html",
              "reports/对照实验报告.md", "reports/美食文化介绍.md", "reports/参考文献.md"]:
        fp = ROOT / p
        print(f"  {'OK ' if fp.exists() else 'MISS'} {p}")


if __name__ == "__main__":
    main()
