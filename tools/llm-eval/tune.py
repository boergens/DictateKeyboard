#!/usr/bin/env python3
"""How sure must the model be? Judges the pools of the shipping code (CandidatePool.kt) with a model's scores.

    tune.py <folder with items.jsonl> <scores.jsonl> [weight]

For words that are in no dictionary (slips, names) and for words that are, but whose keys also mean another
one (schon/schön, im/I'm, brot/Brot), prints what every lead costs and buys. Capitals count here.
"""
import collections, json, sys

items = [json.loads(l) for l in open(sys.argv[1] + "/items.jsonl")]
lp = collections.defaultdict(dict)
for l in open(sys.argv[2]):
    d = json.loads(l)
    lp[d["context"]].update(d["lp"])
weight = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6


def verdict(item):
    pool = item["pool"]
    score = [weight * lp[item["context"]][w] + e for w, e in zip(pool["words"], pool["evidence"])]
    best = max(range(len(score)), key=score.__getitem__)
    return pool["words"][best], score[best] - score[0]


def right(word, item):
    # The first word of a sentence is written small in the texts, and its capital says nothing.
    truth = item["truth"]
    return word == truth or (not item["context"] and word.lower() == truth.lower())


asked = [i for i in items if i["pool"]]
print(f"{len(items)} words, {len(asked)} asked about ({len(asked) / len(items):.0%})")
for known, title in ((False, "in no dictionary"), (True, "a word, but not the only one on these keys")):
    group = [(i, *verdict(i)) for i in asked if i["pool"]["known"] == known]
    fixable = [g for g in group if not right(g[0]["typed"], g[0])]
    fine = [g for g in group if right(g[0]["typed"], g[0])]
    print(f"\n{title}: {len(fixable)} to be changed, {len(fine)} to be left alone")
    print(f"{'lead':>6} {'fixed':>8} {'made worse':>11} {'fine words broken':>18}")
    for lead in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        fixed = sum(1 for i, w, l in fixable if l >= lead and right(w, i))
        worse = sum(1 for i, w, l in fixable if l >= lead and w != i["typed"] and not right(w, i))
        broken = sum(1 for i, w, l in fine if l >= lead and not right(w, i))
        print(f"{lead:>6} {fixed / max(len(fixable), 1):>8.1%} {worse:>11} {broken:>10} ({broken / max(len(fine), 1):.1%})")
    seen = collections.Counter((i["typed"], w) for i, w, l in fine if l >= 2 and not right(w, i))
    print("  broken at 2:", ", ".join(f"{a}→{b}" + (f" ×{n}" if n > 1 else "") for (a, b), n in seen.most_common(14)))


def engine(item):
    lang = "de" if item["group"] == "de" else "en"
    if any(r["known"] for r in item["readings"].values()):
        return item["typed"]
    return item["readings"][lang]["auto"] or item["typed"]


print("\nAll words together, capitals included")
print(f"{'':22} {'right':>7} {'fixed':>7} {'broken':>7}")
def show(name, choose):
    out = [(i, choose(i)) for i in items]
    wrong = [(i, w) for i, w in out if not right(i["typed"], i)]
    good = [(i, w) for i, w in out if right(i["typed"], i)]
    print(f"{name:22} {sum(right(w, i) for i, w in out) / len(out):>7.1%} {sum(right(w, i) for i, w in wrong) / len(wrong):>7.1%} "
          f"{sum(not right(w, i) for i, w in good) / len(good):>7.2%}")
show("as typed", lambda i: i["typed"])
show("today's engine", engine)
for unknown, options in ((4, (1, 2, 3, 4)), (6, (2, 3, 4, 5)), (8, (4, 5, 6))):
    for known in options:
        def choose(i):
            if not i["pool"]:
                return i["typed"]
            w, l = verdict(i)
            return w if l >= (known if i["pool"]["known"] else unknown) else i["typed"]
        show(f"model, lead {unknown} / {known}", choose)
