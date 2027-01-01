"""Choose the two thresholds of the judge on tuning writers and write them into the model's json.

    python thresholds.py models/zh.json zh-tuning-*.npz

A drawing is questioned when `margin` is below its threshold ("looks like X") or `complete` below its own ("something is
missing"). For 1, 2 and 5 % of right drawings questioned, the budget is divided between the two so that the average of caught
look-alikes and caught missing strokes is highest; a look-alike that is also named counts half as much again. `strict` lists
look-alikes that the network mixes up most: there the other character being more probable is enough. Every character weighs
the same.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def quantile(x, w, f):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(len(x) - 1, np.searchsorted(c, f))])


def main():
    a = argparse.ArgumentParser()
    a.add_argument('meta', type=Path)
    a.add_argument('rows', nargs='+', type=Path)
    a.add_argument('--least', type=float, default=.10, help='a strict pair must raise the caught swaps by at least this share')
    a.add_argument('--most', type=float, default=.10, help='and may question at most this share of the right drawings of its character')
    a.add_argument('--dry', action='store_true')
    a = a.parse_args()
    meta = json.loads(a.meta.read_text(encoding='utf-8'))
    chars = meta['chars']
    z = [np.load(f) for f in a.rows]
    r = {k: np.concatenate([q[k] for q in z]) for k in z[0].files}
    part = lambda k: {n: v[r['kind'] == k] for n, v in r.items()}
    right, missing, swap = part(0), part(1), part(2)
    assert len(swap['written']) and len(missing['written']), 'the rows need drawings of look-alikes and drawings without a stroke'
    count = np.bincount(right['written'], minlength=len(chars))
    w = 1 / count[right['written']]
    wm = 1 / count[missing['written']].clip(1)
    pair = np.unique(np.stack([swap['expected'], swap['written']]), axis=1, return_inverse=True)[1].ravel()
    ws = 1 / np.bincount(pair)[pair]
    share = lambda ok, w: float((ok * w).sum() / w.sum())
    print(f"right {len(w)}, missing {len(wm)}, swaps {len(ws)} of {pair.max() + 1} pairs; writers {len(np.unique(right['source'] * 100000. + right['writer']))}; first {share(right['rank'] < 1, w):.2%}")
    out = {}
    strict = {}
    for budget in (.01, .02, .05):
        def at(f, strict):
            """thresholds for the share f of the budget given to the margin, with the strict pairs already paid for"""
            sr = np.array([(e, o) in strict for e, o in zip(right['expected'], right['other'])])
            ss = np.array([(e, o) in strict for e, o in zip(swap['expected'], swap['other'])])
            paid = sr & (right['margin'] < 0)
            tm = quantile(np.where(paid, 1e9, right['margin']), w, max(0., budget * f - share(paid, w)))
            looks = (right['margin'] < tm) | paid
            lo, hi = -60., 60.
            for _ in range(40):                                      # the completeness threshold that fills the budget up
                m = (lo + hi) / 2
                lo, hi = (m, hi) if share(looks | (right['complete'] < m), w) < budget else (lo, m)
            tc = lo
            caught = (swap['margin'] < tm) | (ss & (swap['margin'] < 0))
            return tm, tc, share(caught | (swap['complete'] < tc), ws), share((missing['margin'] < tm) | (missing['complete'] < tc), wm), share(caught, ws), share(looks | (right['complete'] < tc), w)

        worth = lambda x: x[2] + x[3] + x[4] / 2                     # a look-alike that is named helps the writer more than "something is missing"
        best = max((at(f, set()) for f in np.linspace(.05, .95, 19)), key=worth)
        print(f'{budget:.0%}: without strict pairs  margin < {best[0]:.2f}, complete < {best[1]:.2f}: swaps {best[2]:.1%} ({best[4]:.1%} named as a look-alike), missing stroke {best[3]:.1%}')
        # pairs mixed up at this budget: what the rule "the other one is more probable" would add and cost
        ok = set()
        for e, o in {(e, o) for e, o in zip(swap['expected'], swap['written'])}:
            s = (swap['expected'] == e) & (swap['written'] == o)
            q = right['expected'] == e
            gain = np.mean((swap['margin'][s] < 0) & (swap['other'][s] == o) & (swap['margin'][s] >= best[0]) & (swap['complete'][s] >= best[1]))
            cost = np.mean((right['margin'][q] < 0) & (right['other'][q] == o) & (right['margin'][q] >= best[0]) & (right['complete'][q] >= best[1])) if q.any() else 1
            if gain >= a.least and cost <= a.most and gain > 3 * cost:
                ok.add((e, o))
        both = max((at(f, ok) for f in np.linspace(.05, .95, 19)), key=worth)
        print(f'     with {len(ok)} strict pairs     margin < {both[0]:.2f}, complete < {both[1]:.2f}: swaps {both[2]:.1%} ({both[4]:.1%} named), missing stroke {both[3]:.1%}, questioned {both[5]:.2%}')
        print('    ', ' '.join(sorted(chars[e] + '/' + chars[o] for e, o in ok)))
        s = {}
        for e, o in sorted(ok):
            s[chars[e]] = s.get(chars[e], '') + chars[o]
        out[f'{budget:.0%}'] = {'margin': round(both[0], 3), 'complete': round(both[1], 3), 'strict': s}
    if not a.dry:
        meta['thresholds'] = out
        a.meta.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
