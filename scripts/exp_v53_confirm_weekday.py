# -*- coding: utf-8 -*-
"""v53 候选：v52 + confirm_weekday=3（周四确认，周五执行）。

只改向上加仓的确认采样日，不动仓位、风控、溢价门控。
训练/OOS 分离，price 与 nav 双口径验证。仅研究，不执行下单。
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
CAND = copy.deepcopy(BASE)
CAND["confirm_weekday"] = 3
CAND["version"] = "v53-candidate"
CAND["_note"] = "研究候选：v52 + confirm_weekday=3。未晋升。"

TRAIN = ("2014-06-23", "2021-12-31")
OOS = ("2022-01-04", None)
STRESS = {
    "2015": ("2015-06-15", "2016-02-29"),
    "2018": ("2018-01-02", "2019-01-03"),
    "2021_22": ("2021-02-19", "2022-10-31"),
    "2019_21": ("2019-01-04", "2021-02-18"),
}


def ev(cfg, sig, pnl, start, end=None, fee=0.0005):
    _, e = run(cfg, sig, pnl, start, end, fee=fee)
    return V.pack(e)


def main():
    rep = {"base": BASE, "candidate": CAND, "metrics": {}, "stress": {}, "fees": {}, "bootstrap": {}}
    for tag, cfg in (("v52", BASE), ("v53_confirm_thu", CAND)):
        rep["metrics"][tag] = {}
        print(f"\n== {tag} ==", flush=True)
        for cal in ("price", "nav"):
            Pp = exec_panel(V.R, "proxy", cfg, cal)
            Pr = exec_panel(V.Rr, "real", cfg, cal)
            for win, sig, pnl, start, end in (
                ("full", V.R, Pp, BASE_START, None),
                ("train", V.R, Pp, TRAIN[0], TRAIN[1]),
                ("oos", V.R, Pp, OOS[0], None),
                ("real", V.Rr, Pr, V.REAL_START, None),
            ):
                e = ev(cfg, sig, pnl, start, end)
                rep["metrics"][tag][f"{cal}_{win}"] = e
                print(f"  {cal:5} {win:5} {e['cagr']*100:6.2f}% / {e['max_dd']*100:6.2f}% / "
                      f"Cal {e['calmar']:5.3f} / Shp {e['sharpe']:5.3f} / TO {e['turnover']:6.1f}", flush=True)
            if cal == "price":
                res, _ = run(cfg, V.R, Pp, BASE_START, None)
                rep["bootstrap"][tag] = V.bootstrap(res["rets"])

        rep["stress"][tag] = {}
        Pp = exec_panel(V.R, "proxy", cfg, "price")
        for nm, (s, e) in STRESS.items():
            x = ev(cfg, V.R, Pp, s, e)
            rep["stress"][tag][nm] = x
            print(f"  stress {nm:7} total {x['total_ret']*100:+7.2f}%  MDD {x['max_dd']*100:6.2f}%", flush=True)

        rep["fees"][tag] = {}
        for bp in (5, 10, 20, 30):
            x = ev(cfg, V.R, Pp, BASE_START, None, fee=bp / 10000.0)
            rep["fees"][tag][f"{bp}bp"] = x
            print(f"  fee {bp:02d}bp  CAGR {x['cagr']*100:6.2f}%  MDD {x['max_dd']*100:6.2f}%  Cal {x['calmar']:5.3f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(REF, "candidate_cfg_v53_confirm_thu.json"), "w") as f:
        json.dump(CAND, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "exp_v53_confirm_weekday.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("\n[ok] references/candidate_cfg_v53_confirm_thu.json", flush=True)
    print("[ok] out/exp_v53_confirm_weekday.json", flush=True)


BASE_START = "2014-06-23"

if __name__ == "__main__":
    main()
