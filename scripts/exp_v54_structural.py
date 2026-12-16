# -*- coding: utf-8 -*-
"""v54 结构开关复检：以 v53 为基准，测试尚未启用的结构性开关与邻域候选。
训练段选参，OOS / real 只验证；场内价口径（纸面研究）。"""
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
BASE = json.load(open(os.path.join(REF, "final_cfg_v53.json")))
TRAIN = ("2014-06-23", "2021-12-31")
OOS = ("2022-01-04", None)

P_PROXY = exec_panel(V.R, "proxy", BASE, "price")
P_REAL = exec_panel(V.Rr, "real", BASE, "price")


def C(tag, **kw):
    c = copy.deepcopy(BASE)
    c.update(kw)
    c["version"] = tag
    return c


def ev(c, start, end=None, fee=0.0005, panel=P_PROXY, signals=None):
    _, e = run(c, V.R if signals is None else signals, panel, start, end, fee=fee)
    return V.pack(e)


def row(name, c):
    return {"name": name, "train": ev(c, *TRAIN), "oos": ev(c, *OOS),
            "real": ev(c, V.REAL_START, None, panel=P_REAL, signals=V.Rr)}


CANDS = [
    ("base_v53", C("v53")),
    ("recovery_ramp", C("v54_recovery_ramp", recovery_ramp=True, recovery_ramp_min=0.5)),
    ("us_rotation", C("v54_us_rotation", us_rotation=True)),
    ("premium_rotate", C("v54_premium_rotate", premium_rotate=True)),
    ("growth_rotation", C("v54_growth_rotation", growth_rotation=True, growth_rotation_win=60, growth_rotation_t=2.0)),
    ("reversal_filter", C("v54_reversal", reversal_filter=True)),
    ("rsrs_gate", C("v54_rsrs", rsrs_gate=True)),
    ("adx_gate", C("v54_adx", adx_gate=True)),
    ("breadth_gate", C("v54_breadth", breadth_gate=True)),
    ("corr_conditional", C("v54_corr_cond", corr_conditional=True)),
    ("defense_momentum", C("v54_defmom", defense_momentum=True)),
    ("speed_brake_mkt", C("v54_sb_mkt", speed_brake_mkt=True)),
    ("floor_cn10_us11", C("v54_floor", floor_pct={"cn": 10.0, "us": 11.0})),
    ("state1_plus5", C("v54_s1", state_map={**BASE["state_map"], "1": [30, 24]})),
    ("state9_minus5", C("v54_s9", state_map={**BASE["state_map"], "9": [94, 6]})),
    ("reentry_0.25", C("v54_re25", reentry_step=0.25)),
    ("tilt_0.04", C("v54_tilt", premium_tilt_cap=0.04)),
    ("md_0.04", C("v54_md", min_delta=0.04)),
    ("bull_38_52_10", C("v54_bull", growth_split_bull={"159952": 0.38, "159941": 0.52, "513500": 0.10})),
]


def main():
    rows = []
    print(f"{'candidate':<20}{'trCAGR':>9}{'trMDD':>8}{'trCal':>7}"
          f"{'oosCAGR':>9}{'oosMDD':>8}{'oosCal':>7}{'realCal':>8}{'turn':>7}", flush=True)
    for name, c in CANDS:
        r = row(name, c)
        rows.append(r)
        t, o, re = r["train"], r["oos"], r["real"]
        print(f"{name:<20}{t['cagr']*100:8.2f}%{t['max_dd']*100:7.2f}%{t['calmar']:7.3f}"
              f"{o['cagr']*100:8.2f}%{o['max_dd']*100:7.2f}%{o['calmar']:7.3f}"
              f"{re['calmar']:8.3f}{o['turnover']:7.1f}", flush=True)
    json.dump(rows, open(os.path.join(OUT, "exp_v54_structural.json"), "w"), ensure_ascii=False, indent=1)
    print("[ok] out/exp_v54_structural.json", flush=True)


if __name__ == "__main__":
    main()
