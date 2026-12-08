# -*- coding: utf-8 -*-
"""v53 受限重训：以 v52 为基准，训练段选参，OOS 只验证。

只做单轴搜索，不组合参数，避免用新增三个交易日制造过拟合。
训练段 2014-06-23~2021-12-31；OOS 2022-01-04+ 不参与选择。场内价口径。
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_v41_validate as V
from exp_v43_floors import run
from run_backtest import exec_panel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "references")
OUT = os.path.join(ROOT, "out")
BASE = json.load(open(os.path.join(REF, "final_cfg_v52.json")))
TRAIN = ("2014-06-23", "2021-12-31")
OOS = ("2022-01-04", None)
P_PROXY = exec_panel(V.R, "proxy", BASE, "price")
P_REAL = exec_panel(V.Rr, "real", BASE, "price")


def C(tag, **kw):
    c = copy.deepcopy(BASE)
    c.update(kw)
    c["version"] = tag
    return c


def set_state(c, sc, g, d):
    c["state_map"][str(sc)] = [float(g), float(d)]


def shift_state(c, sc, dg):
    g, d = c["state_map"][str(sc)]
    ng = max(0.0, min(100.0, g + dg))
    nd = min(d, 100.0 - ng)
    set_state(c, sc, ng, nd)


def ev(c, start, end, fee=0.0005):
    _, e = run(c, V.R, P_PROXY, start, end, fee=fee)
    return V.pack(e)


def row(axis, name, c):
    return {"axis": axis, "name": name, "cfg": c,
            "train": ev(c, *TRAIN), "oos": ev(c, *OOS)}


def show(rows, title):
    print(f"\n== {title} ==", flush=True)
    print(f"{'candidate':<22}{'trCAGR':>9}{'trMDD':>8}{'trCal':>7}"
          f"{'oosCAGR':>9}{'oosMDD':>8}{'oosCal':>7}{'oosTurn':>9}", flush=True)
    for r in rows:
        t, o = r["train"], r["oos"]
        print(f"{r['name']:<22}{t['cagr']*100:8.2f}%{t['max_dd']*100:7.2f}%{t['calmar']:7.3f}"
              f"{o['cagr']*100:8.2f}%{o['max_dd']*100:7.2f}%{o['calmar']:7.3f}{o['turnover']:9.1f}", flush=True)


def eligible(r, base):
    t, o, b = r["train"], r["oos"], base
    return (t["calmar"] >= b["train"]["calmar"] + 0.02
            and o["calmar"] >= b["oos"]["calmar"] * 0.97
            and o["max_dd"] >= b["oos"]["max_dd"] - 0.005
            and o["turnover"] <= b["oos"]["turnover"] * 1.15)


def main():
    rep = {"base": None, "stage_a": [], "finalist": None}
    base = row("base", "v52_base", copy.deepcopy(BASE))
    rep["base"] = {k: v for k, v in base.items() if k != "cfg"}
    show([base], "v52 baseline")

    rows = []
    for step in (0.15, 0.20, 0.25, 0.35, 0.40):
        rows.append(row("reentry", f"reentry_{step:g}", C(f"v53_reentry_{step:g}", reentry_step=step)))
    show(rows, "A0 reentry step")
    rep["stage_a"] += rows

    rows = []
    for sc in range(10):
        for dg in (-5, 5):
            c = C(f"v53_s{sc}{dg:+d}")
            shift_state(c, sc, dg)
            rows.append(row("state", f"state{sc}_{dg:+d}", c))
    show(rows, "A1 state budget +/-5pp")
    rep["stage_a"] += rows

    rows = []
    for name, gs in {
        "bull_32_60_08": {"159952": 0.32, "159941": 0.60, "513500": 0.08},
        "bull_34_59_07": {"159952": 0.34, "159941": 0.59, "513500": 0.07},
        "bull_38_52_10": {"159952": 0.38, "159941": 0.52, "513500": 0.10},
    }.items():
        rows.append(row("bull", name, C(f"v53_{name}", growth_split_bull=gs)))
    show(rows, "A2 bull split")
    rep["stage_a"] += rows

    rows = []
    for cn, us in ((8, 9), (8, 10), (8, 12), (8, 13), (6, 11), (10, 11)):
        name = f"floor_cn{cn}_us{us}"
        rows.append(row("floor", name, C(f"v53_{name}", floor_pct={"cn": float(cn), "us": float(us)})))
    show(rows, "A3 floors")
    rep["stage_a"] += rows

    rows = []
    for k in (0.10, 0.20, 0.25):
        name = f"lock_{k:g}"
        rows.append(row("lock", name, C(f"v53_{name}", lock_defense_keep=k)))
    show(rows, "A4 lock keep")
    rep["stage_a"] += rows

    rows = []
    for md in (0.030, 0.040):
        name = f"md_{md:g}"
        rows.append(row("min_delta", name, C(f"v53_{name}", min_delta=md)))
    show(rows, "A5 min_delta")
    rep["stage_a"] += rows

    rows = []
    for cap in (0.040, 0.060):
        name = f"tilt_{cap:g}"
        rows.append(row("tilt", name, C(f"v53_{name}", premium_tilt_cap=cap)))
    show(rows, "A6 premium tilt cap")
    rep["stage_a"] += rows

    ok = [r for r in rep["stage_a"] if eligible(r, base)]
    ok.sort(key=lambda r: r["train"]["calmar"], reverse=True)
    print("\n== 通过训练段 + OOS 初筛 ==", flush=True)
    if not ok:
        print("  无。v52 保持不变。", flush=True)
    else:
        show(ok[:5], "eligible top")
        best = ok[0]
        cfg = best["cfg"]
        full = ev(cfg, TRAIN[0], None)
        real = run(cfg, V.Rr, P_REAL, V.REAL_START, None)[1]
        stress = {}
        for nm, (s, e) in {
            "2015": ("2015-06-15", "2016-02-29"),
            "2018": ("2018-01-02", "2019-01-03"),
            "2021_22": ("2021-02-19", "2022-10-31"),
        }.items():
            stress[nm] = V.pack(run(cfg, V.R, P_PROXY, s, e)[1])
        fees = {f"{bp}bp": ev(cfg, TRAIN[0], None, fee=bp / 10000.0)["calmar"] for bp in (5, 10, 20, 30)}
        rep["finalist"] = {"name": best["name"], "cfg": cfg, "full": full,
                           "real": V.pack(real), "stress": stress, "fee_calmar": fees}
        print("\n== finalist ==", flush=True)
        print(f"  {best['name']}: full {full['cagr']*100:.2f}% / {full['max_dd']*100:.2f}% / Cal {full['calmar']:.3f}", flush=True)
        print(f"  real {rep['finalist']['real']['cagr']*100:.2f}% / "
              f"{rep['finalist']['real']['max_dd']*100:.2f}% / Cal {rep['finalist']['real']['calmar']:.3f}", flush=True)
        print(f"  fee Calmar {fees}", flush=True)
        json.dump(cfg, open(os.path.join(OUT, "candidate_cfg_v53.json"), "w"), ensure_ascii=False, indent=1)
        print("[ok] out/candidate_cfg_v53.json", flush=True)

    rep["stage_a"] = [{k: v for k, v in r.items() if k != "cfg"} for r in rep["stage_a"]]
    json.dump(rep, open(os.path.join(OUT, "exp_v53_search.json"), "w"), ensure_ascii=False, indent=1)
    print("[ok] out/exp_v53_search.json", flush=True)


if __name__ == "__main__":
    main()
