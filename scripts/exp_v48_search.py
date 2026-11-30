# -*- coding: utf-8 -*-
"""v48 重训：训练段选参(2014-06-23~2021-12-31)，OOS(2022-01-04+)只验证。
分阶段：单维敏感性 -> 小网格 -> 稳健性。场内价口径，不改变策略核心逻辑。
"""
import copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_v41_validate as V
from exp_v43_floors import run
from run_backtest import exec_panel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
BASE = json.load(open(os.path.join(ROOT, "references", "final_cfg_v47.json")))
TRAIN = ("2014-06-23", "2021-12-31")
OOS = ("2022-01-04", None)
P = exec_panel(V.R, "proxy", BASE, "price")
Pr = exec_panel(V.Rr, "real", BASE, "price")


def C(tag, **kw):
    c = copy.deepcopy(BASE)
    c.update(kw)
    c["version"] = tag
    return c


def ev(c, window):
    start, end = TRAIN if window == "train" else OOS
    _, e = run(c, V.R, P, start, end)
    return e


def row(name, c):
    tr, oo = ev(c, "train"), ev(c, "oos")
    return {"name": name, "train": V.pack(tr), "oos": V.pack(oo)}


def show(rows, title):
    print(f"\n== {title} ==", flush=True)
    print(f"{'candidate':<24}{'train CAGR':>10}{'MDD':>8}{'Cal':>7}{'OOS CAGR':>10}{'MDD':>8}{'Cal':>7}", flush=True)
    for r in rows:
        t, o = r["train"], r["oos"]
        print(f"{r['name']:<24}{t['cagr']*100:9.2f}%{t['max_dd']*100:7.2f}%{t['calmar']:7.3f}"
              f"{o['cagr']*100:9.2f}%{o['max_dd']*100:7.2f}%{o['calmar']:7.3f}", flush=True)


def main():
    rep = {"stage_a": {}, "stage_b": {}, "stage_c": {}}
    base = row("v47_base", BASE)
    show([base], "v47 baseline")

    # A1: 国内有效底仓 (exclude 159232 后 floor_pct.cn/2)
    rows = [base]
    for cn in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        c = C(f"cn{cn:g}", floor_pct={"cn": cn * 2.0, "us": 11.0})
        rows.append(row(f"cn_eff_{cn:g}", c))
    show(rows, "A1 CN floor")
    rep["stage_a"]["cn_floor"] = rows

    # A2: 海外底仓
    rows = [base]
    for us in (8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0):
        c = C(f"us{us:g}", floor_pct={"cn": 8.0, "us": us})
        rows.append(row(f"us_floor_{us:g}", c))
    show(rows, "A2 US floor")
    rep["stage_a"]["us_floor"] = rows

    # A3: 深熊锁红利腿保留
    rows = [base]
    for k in (0.0, 0.05, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0):
        c = C(f"keep{k:g}", lock_defense_keep=k)
        rows.append(row(f"keep_{k:g}", c))
    show(rows, "A3 lock_defense_keep")
    rep["stage_a"]["keep"] = rows

    # A4: 打分模式
    rows = [base]
    for m in ("base", "dedup_us", "tech_confirm", "us_lead", "cn_lead"):
        c = C(f"score_{m}", score_mode=m)
        rows.append(row(f"score_{m}", c))
    show(rows, "A4 score_mode")
    rep["stage_a"]["score"] = rows

    # A5: 溢价数据滞后 (2=严格T-2, 1=T-1)
    rows = [base]
    for s in (1, 2, 3, 4, 5):
        c = C(f"prem{s}", premium_shift=s)
        rows.append(row(f"premium_shift_{s}", c))
    show(rows, "A5 premium_shift")
    rep["stage_a"]["premium_shift"] = rows

    # A6: 结构闸门窗口/模式
    rows = [base]
    for tag, kw in (
        ("single100", {"gate_windows": [], "gate_mode": "majority", "gate_win": 100}),
        ("single120", {"gate_windows": [], "gate_mode": "majority", "gate_win": 120}),
        ("w80_100_120_all", {"gate_windows": [80, 100, 120], "gate_mode": "all"}),
        ("w80_100_120_any", {"gate_windows": [80, 100, 120], "gate_mode": "any"}),
        ("w60_100_140_maj", {"gate_windows": [60, 100, 140], "gate_mode": "majority"}),
        ("w80_120_maj", {"gate_windows": [80, 120], "gate_mode": "majority"}),
        ("w100_120_maj", {"gate_windows": [100, 120], "gate_mode": "majority"}),
        ("w60_80_100_120_maj", {"gate_windows": [60, 80, 100, 120], "gate_mode": "majority"}),
    ):
        c = C(tag, **kw)
        rows.append(row(tag, c))
    show(rows, "A6 gate windows")
    rep["stage_a"]["gate"] = rows

    # 仅保留摘要指标，避免 JSON 体积过大
    json.dump(rep, open(os.path.join(OUT, "exp_v48_stage_a.json"), "w"), ensure_ascii=False, indent=1)
    print("\n[ok] out/exp_v48_stage_a.json", flush=True)


if __name__ == "__main__":
    main()
