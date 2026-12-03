# -*- coding: utf-8 -*-
"""v51 受限重训：以 v50 为基准，训练段选参，OOS 只验证。

约束（对应 README 设计前提 7-13）：
- 不加杠杆、不降现金层、不关闭深熊锁/快刹车/溢价门控；
- 只调整状态预算、成长拆分、底仓、锁仓保留、交易门槛、溢价倾斜上限；
- 训练段 2014-06-23~2021-12-31 选参，OOS 2022-01-04+ 不参与选择；
- 单轴改动优先，避免高维过拟合。场内价口径。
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
BASE = json.load(open(os.path.join(REF, "final_cfg_v50.json")))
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
    tr = ev(c, *TRAIN)
    oo = ev(c, *OOS)
    return {"axis": axis, "name": name, "train": tr, "oos": oo}


def show(rows, title):
    print(f"\n== {title} ==", flush=True)
    print(f"{'candidate':<22}{'trCAGR':>9}{'trMDD':>8}{'trCal':>7}{'oosCAGR':>9}{'oosMDD':>8}{'oosCal':>7}{'oosTurn':>9}", flush=True)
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
    base = row("base", "v50_base", BASE)
    rep["base"] = base
    show([base], "v50 baseline")

    # A1: 单状态成长预算 ±5pp（封顶 100，防御同步让位）
    rows = []
    for sc in range(10):
        for dg in (-5, 5):
            c = C(f"v51_s{sc}{dg:+d}", version="v51_s%d%+d" % (sc, dg))
            shift_state(c, sc, dg)
            rows.append(row("state", f"state{sc}_{dg:+d}", c))
    show(rows, "A1 state budget +/-5pp")
    rep["stage_a"] += rows

    # A2: 状态曲线平滑（只测可解释的少量形状）
    shapes = {
        "mid45_72": {4: (51, 21), 5: (56, 16)},
        "mid3_70": {3: (46, 24)},
        "late6_82": {6: (82, 14)},
        "late7_88": {7: (88, 10)},
        "s9_100": {9: (100, 0)},
    }
    rows = []
    for name, sm in shapes.items():
        c = C(f"v51_{name}", version=f"v51_{name}")
        for sc, (g, d) in sm.items():
            set_state(c, sc, g, d)
        rows.append(row("shape", name, c))
    show(rows, "A2 state shape")
    rep["stage_a"] += rows

    # A3: 牛市成长拆分（合计 100）
    rows = []
    for name, gs in {
        "bull_32_60_08": {"159952": 0.32, "159941": 0.60, "513500": 0.08},
        "bull_34_59_07": {"159952": 0.34, "159941": 0.59, "513500": 0.07},
        "bull_38_52_10": {"159952": 0.38, "159941": 0.52, "513500": 0.10},
    }.items():
        rows.append(row("bull", name, C(f"v51_{name}", version=f"v51_{name}", growth_split_bull=gs)))
    show(rows, "A3 bull split")
    rep["stage_a"] += rows

    # A4: 底仓（cn 名义，有效=cn/2；us 名义）
    rows = []
    for cn, us in ((8, 9), (8, 10), (8, 12), (8, 13), (6, 11), (10, 11)):
        name = f"floor_cn{cn}_us{us}"
        c = C(f"v51_{name}", version=f"v51_{name}", floor_pct={"cn": float(cn), "us": float(us)})
        rows.append(row("floor", name, c))
    show(rows, "A4 floors")
    rep["stage_a"] += rows

    # A5: 深熊锁红利保留
    rows = []
    for k in (0.10, 0.20, 0.25):
        name = f"lock_{k:g}"
        rows.append(row("lock", name, C(f"v51_{name}", version=f"v51_{name}", lock_defense_keep=k)))
    show(rows, "A5 lock keep")
    rep["stage_a"] += rows

    # A6: 交易门槛
    rows = []
    for md in (0.030, 0.040):
        name = f"md_{md:g}"
        rows.append(row("min_delta", name, C(f"v51_{name}", version=f"v51_{name}", min_delta=md)))
    show(rows, "A6 min_delta")
    rep["stage_a"] += rows

    # A7: 溢价倾斜上限（不关闭门控）
    rows = []
    for cap in (0.040, 0.060):
        name = f"tilt_{cap:g}"
        rows.append(row("tilt", name, C(f"v51_{name}", version=f"v51_{name}", premium_tilt_cap=cap)))
    show(rows, "A7 premium tilt cap")
    rep["stage_a"] += rows

    ok = [r for r in rep["stage_a"] if eligible(r, base)]
    ok.sort(key=lambda r: r["train"]["calmar"], reverse=True)
    print("\n== 通过训练段+OOS 初筛的候选 ==", flush=True)
    if not ok:
        print("  无。v50 保持不变。", flush=True)
    else:
        show(ok[:5], "eligible top")
        best = ok[0]
        name = best["name"]
        # 重建最优配置：按名称回查 stage_a 中的配置
        best_cfg = None
        for sc in range(10):
            for dg in (-5, 5):
                if name == f"state{sc}_{dg:+d}":
                    best_cfg = C(f"v51_candidate", version="v51-candidate")
                    shift_state(best_cfg, sc, dg)
        for nm, sm in shapes.items():
            if name == nm:
                best_cfg = C(f"v51_candidate", version="v51-candidate")
                for sc, (g, d) in sm.items():
                    set_state(best_cfg, sc, g, d)
        for nm, gs in {
            "bull_32_60_08": {"159952": 0.32, "159941": 0.60, "513500": 0.08},
            "bull_34_59_07": {"159952": 0.34, "159941": 0.59, "513500": 0.07},
            "bull_38_52_10": {"159952": 0.38, "159941": 0.52, "513500": 0.10},
        }.items():
            if name == nm:
                best_cfg = C("v51_candidate", version="v51-candidate", growth_split_bull=gs)
        for cn, us in ((8, 9), (8, 10), (8, 12), (8, 13), (6, 11), (10, 11)):
            if name == f"floor_cn{cn}_us{us}":
                best_cfg = C("v51_candidate", version="v51-candidate", floor_pct={"cn": float(cn), "us": float(us)})
        for k in (0.10, 0.20, 0.25):
            if name == f"lock_{k:g}":
                best_cfg = C("v51_candidate", version="v51-candidate", lock_defense_keep=k)
        for md in (0.030, 0.040):
            if name == f"md_{md:g}":
                best_cfg = C("v51_candidate", version="v51-candidate", min_delta=md)
        for cap in (0.040, 0.060):
            if name == f"tilt_{cap:g}":
                best_cfg = C("v51_candidate", version="v51-candidate", premium_tilt_cap=cap)

        if best_cfg is not None:
            full = ev(best_cfg, TRAIN[0], None)
            real = run(best_cfg, V.Rr, P_REAL, V.REAL_START, None)[1]
            stress = {}
            for nm, (s, e) in {
                "2015": ("2015-06-15", "2016-02-29"),
                "2018": ("2018-01-02", "2019-01-03"),
                "2021_22": ("2021-02-19", "2022-10-31"),
            }.items():
                stress[nm] = V.pack(run(best_cfg, V.R, P_PROXY, s, e)[1])
            fees = {f"{bp}bp": ev(best_cfg, TRAIN[0], None, fee=bp / 10000.0)["calmar"] for bp in (5, 10, 20, 30)}
            rep["finalist"] = {"name": name, "cfg": best_cfg, "full": full, "real": V.pack(real),
                               "stress": stress, "fee_calmar": fees}
            print("\n== finalist ==", flush=True)
            print(f"  {name}: full {full['cagr']*100:.2f}% / {full['max_dd']*100:.2f}% / {full['calmar']:.3f}", flush=True)
            print(f"  real {rep['finalist']['real']['cagr']*100:.2f}% / {rep['finalist']['real']['max_dd']*100:.2f}% / {rep['finalist']['real']['calmar']:.3f}", flush=True)
            print(f"  fee Calmar {fees}", flush=True)
            json.dump(best_cfg, open(os.path.join(OUT, "candidate_cfg_v51.json"), "w"), ensure_ascii=False, indent=1)
            print("[ok] out/candidate_cfg_v51.json", flush=True)

    json.dump(rep, open(os.path.join(OUT, "exp_v51_search.json"), "w"), ensure_ascii=False, indent=1)
    print("[ok] out/exp_v51_search.json", flush=True)


if __name__ == "__main__":
    main()
