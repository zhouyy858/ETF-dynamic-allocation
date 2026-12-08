# -*- coding: utf-8 -*-
"""v53 confirmation-day/week sensitivity study, research only.

All variants use v52 unchanged except score_confirm_weeks/confirm_weekday.
Signals are still read through SignalSet._idx (T-1 close); this script does
not introduce an execution-time shortcut.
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


def ev(cfg, sig, pnl, start, end=None, fee=0.0005):
    _, e = run(cfg, sig, pnl, start, end, fee=fee)
    return V.pack(e)


def main():
    variants = {
        "v52_base": BASE,
        "confirm_mon_2w": ("confirm_weekday", 0, "score_confirm_weeks", 2),
        "confirm_tue_2w": ("confirm_weekday", 1, "score_confirm_weeks", 2),
        "confirm_wed_2w": ("confirm_weekday", 2, "score_confirm_weeks", 2),
        "confirm_thu_2w": ("confirm_weekday", 3, "score_confirm_weeks", 2),
        "confirm_fri_2w": ("confirm_weekday", 4, "score_confirm_weeks", 2),
        "confirm_thu_1w": ("confirm_weekday", 3, "score_confirm_weeks", 1),
        "confirm_wed_1w": ("confirm_weekday", 2, "score_confirm_weeks", 1),
    }
    cfgs = {"v52_base": copy.deepcopy(BASE)}
    for name, spec in variants.items():
        if name == "v52_base":
            continue
        c = copy.deepcopy(BASE)
        c["confirm_weekday"] = spec[1]
        c["score_confirm_weeks"] = spec[3]
        c["version"] = "v53-" + name
        c["_note"] = "research only; v52 + confirmation timing"
        cfgs[name] = c

    rep = {"base": BASE, "variants": {}}
    for name, cfg in cfgs.items():
        rep["variants"][name] = {"cfg": cfg, "metrics": {}, "fees": {}}
        print(f"\n== {name} ==", flush=True)
        for cal in ("price", "nav"):
            Pp = exec_panel(V.R, "proxy", cfg, cal)
            Pr = exec_panel(V.Rr, "real", cfg, cal)
            for win, sig, pnl, start, end in (
                ("full", V.R, Pp, TRAIN[0], None),
                ("train", V.R, Pp, TRAIN[0], TRAIN[1]),
                ("oos", V.R, Pp, OOS[0], None),
                ("real", V.Rr, Pr, V.REAL_START, None),
            ):
                e = ev(cfg, sig, pnl, start, end)
                rep["variants"][name]["metrics"][f"{cal}_{win}"] = e
                print(
                    f"  {cal:5} {win:5} {e['cagr']*100:6.2f}% / "
                    f"{e['max_dd']*100:6.2f}% / Cal {e['calmar']:5.3f} / "
                    f"Shp {e['sharpe']:5.3f} / TO {e['turnover']:6.1f}",
                    flush=True,
                )
        Pp = exec_panel(V.R, "proxy", cfg, "price")
        for bp in (10, 20, 30):
            e = ev(cfg, V.R, Pp, TRAIN[0], None, fee=bp / 10000.0)
            rep["variants"][name]["fees"][f"{bp}bp"] = e
            print(
                f"  fee {bp:02d}bp  CAGR {e['cagr']*100:6.2f}%  "
                f"MDD {e['max_dd']*100:6.2f}%  Cal {e['calmar']:5.3f}",
                flush=True,
            )

    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "exp_v53_confirm_variants.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n[ok] out/exp_v53_confirm_variants.json", flush=True)


if __name__ == "__main__":
    main()
