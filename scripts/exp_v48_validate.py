# -*- coding: utf-8 -*-
"""v48 候选完整验证：全历史/训练/OOS/real、费用、压力、分阶段、bootstrap、合成共振。"""
import copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_v41_validate as V
from exp_v43_floors import run
from run_backtest import exec_panel, make_periods
from stress_test import synthetic_resonance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
BASE = json.load(open(os.path.join(ROOT, "references", "final_cfg_v47.json")))


def C(tag, cn, us, k):
    c = copy.deepcopy(BASE)
    c.update({"floor_pct": {"cn": cn * 2.0, "us": us}, "lock_defense_keep": k, "version": tag})
    return c


CANDS = {
    "v47_base": copy.deepcopy(BASE),
    "v48a_cn5_us11_k25": C("v48a", 5.0, 11.0, 0.25),
    "v48b_cn6_us11_k25": C("v48b", 6.0, 11.0, 0.25),
    "v48c_cn6_us10_k25": C("v48c", 6.0, 10.0, 0.25),
}
STRESS = (("2015股灾", "2015-06-15", "2016-02-29"), ("2018熊市", "2018-01-02", "2019-01-03"),
          ("2021-22熊市", "2021-02-19", "2022-10-31"), ("2019-21牛", "2019-01-04", "2021-02-18"),
          ("2023-24震荡", "2023-01-03", "2024-08-30"))


def main():
    rep = {"metrics": {}, "costs": {}, "stress": {}, "bootstrap": {}, "synth": {}, "periods": {}}
    P = exec_panel(V.R, "proxy", BASE, "price")
    Pr = exec_panel(V.Rr, "real", BASE, "price")
    for name, c in CANDS.items():
        pp = exec_panel(V.R, "proxy", c, "price")
        pr = exec_panel(V.Rr, "real", c, "price")
        rep["metrics"][name] = {}
        print("\n" + name, flush=True)
        for layer, sig, pnl, start, end in (("proxy", V.R, pp, V.PROXY_START, None),
                                            ("train", V.R, pp, V.PROXY_START, "2021-12-31"),
                                            ("oos", V.R, pp, V.OOS_START, None),
                                            ("real", V.Rr, pr, V.REAL_START, None)):
            res, e = run(c, sig, pnl, start, end)
            rep["metrics"][name][layer] = V.pack(e)
            print(f"  {layer:5} {e['cagr']*100:6.2f}% / {e['max_dd']*100:6.2f}% / "
                  f"Cal {e['calmar']:5.3f} / Sharpe {e['sharpe']:5.3f} / TO {e['turnover']:6.1f} / Cash {e['avg_cash']*100:4.1f}%", flush=True)
            if layer == "proxy":
                rep["bootstrap"][name] = V.bootstrap(res["rets"])
        rep["costs"][name] = {}
        for bp in (5, 10, 20, 30):
            _, e = run(c, V.R, pp, V.PROXY_START, None, fee=bp / 10000.0)
            rep["costs"][name][f"{bp}bp"] = V.pack(e)
            print(f"  {bp:02d}bp  {e['cagr']*100:6.2f}% / {e['max_dd']*100:6.2f}% / Cal {e['calmar']:5.3f}", flush=True)
        res_p, _ = run(c, V.R, pp, V.PROXY_START, None)
        rep["periods"][name] = V.evaluate(res_p, periods=make_periods(pp.index[-1].date()))["periods"]
    print("\n== stress ==", flush=True)
    for sn, start, end in STRESS:
        rep["stress"][sn] = {}
        for name, c in CANDS.items():
            pp = exec_panel(V.R, "proxy", c, "price")
            _, e = run(c, V.R, pp, start, end)
            rep["stress"][sn][name] = V.pack(e)
            print(f"  {sn:10} {name:18} {e['cagr']*100:7.2f}% / {e['max_dd']*100:7.2f}% / Cal {e['calmar']:5.2f}", flush=True)
    print("\n== synth resonance ==", flush=True)
    for tag, us, cn, idx in (("std", -0.30, -0.20, -0.25), ("hard", -0.40, -0.30, -0.35)):
        synth, _ = synthetic_resonance(Pr, ("2024-09-02", "2026-07-31"), us, cn, idx)
        rep["synth"][tag] = {}
        for name, c in CANDS.items():
            _, e = run(c, synth, synth, "2024-09-02", "2026-07-31")
            rep["synth"][tag][name] = V.pack(e)
            print(f"  {tag:4} {name:18} {e['cagr']*100:7.2f}% / {e['max_dd']*100:7.2f}% / Cal {e['calmar']:5.2f}", flush=True)
    json.dump(rep, open(os.path.join(OUT, "exp_v48_validate.json"), "w"), ensure_ascii=False, indent=1)
    print("\n[ok] out/exp_v48_validate.json", flush=True)


if __name__ == "__main__":
    main()
