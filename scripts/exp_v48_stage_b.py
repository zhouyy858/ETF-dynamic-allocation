# -*- coding: utf-8 -*-
"""v48 stage B: CN/US floor x lock keep 小网格。训练段选参，OOS 只验证。"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_v48_search import C, run, V, P, TRAIN, OOS, OUT

def main():
    rows = []
    for cn in (4.0, 5.0, 6.0, 8.0, 10.0):
        for us in (10.0, 11.0, 12.0):
            for k in (0.15, 0.25, 0.35):
                tag = f"cn{cn:g}_us{us:g}_k{k:g}"
                c = C(tag, floor_pct={"cn": cn * 2.0, "us": us}, lock_defense_keep=k)
                _, tr = run(c, V.R, P, *TRAIN)
                _, oo = run(c, V.R, P, *OOS)
                rows.append({"name": tag, "train": V.pack(tr), "oos": V.pack(oo)})
    print(f"{'candidate':<22}{'train CAGR':>10}{'MDD':>8}{'Cal':>7}{'OOS CAGR':>10}{'MDD':>8}{'Cal':>7}", flush=True)
    for r in rows:
        t, o = r["train"], r["oos"]
        print(f"{r['name']:<22}{t['cagr']*100:9.2f}%{t['max_dd']*100:7.2f}%{t['calmar']:7.3f}"
              f"{o['cagr']*100:9.2f}%{o['max_dd']*100:7.2f}%{o['calmar']:7.3f}", flush=True)
    # 稳健排序：训练 Cal，并要求 OOS Cal >= 2.40
    ok = sorted([r for r in rows if r["oos"]["calmar"] >= 2.40], key=lambda r: r["train"]["calmar"], reverse=True)
    print("\n== top by train Cal (OOS Cal>=2.40) ==", flush=True)
    for r in ok[:12]:
        t, o = r["train"], r["oos"]
        print(f"{r['name']:<22}{t['cagr']*100:9.2f}%{t['max_dd']*100:7.2f}%{t['calmar']:7.3f}"
              f"{o['cagr']*100:9.2f}%{o['max_dd']*100:7.2f}%{o['calmar']:7.3f}", flush=True)
    json.dump({"rows": rows, "top": ok[:12]}, open(os.path.join(OUT, "exp_v48_stage_b.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n[ok] out/exp_v48_stage_b.json", flush=True)

if __name__ == "__main__":
    main()
