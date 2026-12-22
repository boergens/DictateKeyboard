#!/usr/bin/env python3
"""Compares language models with the shipping correction engine on the same simulated typing.

    evaluate.py contexts <folder>            items.jsonl -> contexts.jsonl, the input of score.cpp
    evaluate.py report <folder> <scores...>  what each scores file (name.scores.jsonl) is worth

Every number is about whole words as Space would leave them. `fixed` are the slips, `restor` the words that
only lack what plain letter keys cannot type (cant, schon for schön), and `broken` is the one to watch: a word
that was typed correctly and came out wrong. Models are tuned on the odd sentences and measured on the even ones and
the other way round, so no number is measured on the sentences it was tuned on.
"""
import collections, json, math, pathlib, random, sys

LANGS = ("en", "de", "es")
TOUCH_SIGMA2 = 0.2                       # TouchScoring.TOUCH_SIGMA2
# log P(what was typed | the candidate) where the taps say nothing
KIND = {"length": -5.0, "swapped": -4.5, "letter": -7.0, "same-keys": -0.7}
GROUPS = []
TITLES = {"en": "English", "de": "German", "mix": "mixed", "names": "names and slang"}
KEEP = 24                                # candidates a phone would score per word


def load(folder):
    return [json.loads(l) for l in open(folder / "items.jsonl")]


def pool(item):
    """Every candidate in any language with the evidence of the fingers, best guesses first."""
    out = {}
    for lang in LANGS:
        for c in item["readings"][lang]["candidates"]:
            if c["kind"] == "touch":
                ch = -c["cost"] / (2 * TOUCH_SIGMA2)
            elif c["kind"] == "same-keys" and c["word"].lower() == item["typed"]:
                ch = 0.0
            else:
                ch = KIND[c["kind"]]
            prior = max(c["freq"] - 128, 0) / 127 * 4.0
            old = out.get(c["word"])
            if old is None or old[0] + old[1] < ch + prior:
                out[c["word"]] = (ch, prior)
    ranked = sorted(out, key=lambda w: -(out[w][0] + out[w][1]))[:KEEP]
    result = {w: out[w][0] for w in ranked}
    item["prior"] = {w: out[w][1] for w in ranked}
    if not any(w.lower() == item["typed"] for w in result):
        result[item["typed"]] = 0.0      # leaving it alone is always possible
    return result


def contexts(folder):
    words = collections.defaultdict(set)
    for item in load(folder):
        words[item["context"]].update(pool(item))
        words[item["context"]].add(item["truth"])
    with open(folder / "contexts.jsonl", "w") as f:
        for context, w in words.items():
            f.write(json.dumps({"context": context, "words": sorted(w)}, ensure_ascii=False) + "\n")
    print(len(words), "contexts,", sum(map(len, words.values())), "candidates")


def same(a, b):
    return a.lower() == b.lower()


def engine(item, active):
    """What the keyboard does today with multilingual typing on and `active` as its language."""
    if any(item["readings"][l]["known"] for l in LANGS):
        return item["typed"]
    return item["readings"][active]["auto"] or item["typed"]


def engine_strip(item, active):
    if any(item["readings"][l]["known"] for l in LANGS):
        return [item["typed"]]
    r = item["readings"][active]
    return list(dict.fromkeys([item["typed"]] + ([r["auto"]] if r["auto"] else []) + r["strip"]))[:4]


def choose(item, lp, weight, margin):
    """The model's word, but only when it beats leaving the typed one alone by `margin`."""
    unknown = not any(item["readings"][l]["known"] for l in LANGS)
    score = {}
    for w, ch in item["pool"].items():
        s = weight * max(lp[w], -30.0) + ch
        if same(w, item["typed"]) and unknown:
            s -= 6.0                     # no dictionary has it
        score[w] = s
    ranked = sorted(score, key=lambda w: -score[w])
    keep = max(score[w] for w in score if same(w, item["typed"]))
    best = ranked[0]
    return (best if same(best, item["typed"]) or score[best] - keep >= margin else item["typed"]), ranked


def rates(items, results):
    typo = [r for i, r in zip(items, results) if i["slip"]]
    bare = [r for i, r in zip(items, results) if not i["slip"] and not same(i["typed"], i["truth"])]
    fine = [r for i, r in zip(items, results) if not i["slip"] and same(i["typed"], i["truth"])]
    mean = lambda r: sum(r) / max(len(r), 1)
    return mean(typo), mean(bare), 1 - mean(fine), mean(results)


def show(name, items, results, extra=""):
    parts = []
    for group in GROUPS:
        sel = [k for k, i in enumerate(items) if i["group"] == group]
        fixed, restored, broken, right = rates([items[k] for k in sel], [results[k] for k in sel])
        parts.append(f"{fixed:6.1%} {restored:6.1%} {broken:6.1%} {right:6.1%}")
    print(f"{name:26}" + " | ".join(parts) + "  " + extra)


def interval(items, a, b):
    """95 % interval of the difference in words that come out right, resampling whole sentences."""
    by = collections.defaultdict(list)
    for i, x, y in zip(items, a, b):
        by[i["sentence"]].append((x, y))
    keys, rng, diffs = list(by), random.Random(1), []
    for _ in range(1000):
        s = [p for k in rng.choices(keys, k=len(keys)) for p in by[k]]
        diffs.append(sum(x - y for x, y in s) / len(s))
    diffs.sort()
    return diffs[25], diffs[974]


def report(folder, files):
    items = [i for i in load(folder)]
    GROUPS[:] = [g for g in TITLES if any(i["group"] == g for i in items)]
    for i in items:
        i["pool"] = pool(i)
    n_typo = sum(1 for i in items if i["slip"])
    reach = sum(1 for i in items if i["slip"] and any(same(w, i["truth"].replace("'", "'")) for w in i["pool"])) / n_typo
    print(f"{len(items)} words, {n_typo} with a slip; the intended word is among the candidates for {reach:.1%} of the slips\n")
    print(f"{'':26}" + " | ".join(f"{TITLES.get(g, g):^27}" for g in GROUPS))
    print(f"{'':26}" + " | ".join(f"{'fixed':>6} {'restor':>6} {'broken':>6} {'right':>6}" for _ in GROUPS))
    base = {}
    for name, active in (("today, English active", lambda i: "en"), ("today, best language", lambda i: "de" if i["group"] == "de" else "en")):
        base[name] = [same(engine(i, active(i)), i["truth"]) for i in items]
        show(name, items, base[name])
    today = base["today, best language"]
    for file in [None] + files:
        lps = {}
        nexts = {}
        for l in open(file) if file else ():
            d = json.loads(l)
            lps.setdefault(d["context"], {}).update(d["lp"]); nexts[d["context"]] = d["next"]
        name = pathlib.Path(file).name.replace(".scores.jsonl", "") if file else "all languages, no model"
        lp_of = (lambda i: lps[i["context"]]) if file else (lambda i: {w: i["prior"].get(w, 0.0) for w in i["pool"]})
        grid = [(w, m) for w in (0.4, 0.6, 0.8, 1.0, 1.3) for m in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)]
        table = {g: [same(choose(i, lp_of(i), *g)[0], i["truth"]) for i in items] for g in grid}
        results = [False] * len(items)
        used = []
        for half in (0, 1):
            tune = [k for k, i in enumerate(items) if i["sentence"] % 2 != half]
            test = [k for k, i in enumerate(items) if i["sentence"] % 2 == half]
            def value(g):                # a broken word costs three missed fixes
                worth = 0
                for k in tune:
                    if table[g][k]:
                        worth += 1
                    elif same(items[k]["typed"], items[k]["truth"]):
                        worth -= 3
                return worth
            g = max(grid, key=value); used.append(g)
            for k in test:
                results[k] = table[g][k]
        lo, hi = interval(items, results, today)
        show(name, items, results, f"vs today {lo:+.1%}..{hi:+.1%}  weight,margin {used}")
        if file:
            report.nexts[name] = nexts
        report.judges[name] = lp_of if not file else (lambda i, lps=lps: lps[i["context"]])
        report.strips[name] = [choose(i, lp_of(i), *used[0])[1] for i in items]

    print("\nOne setting for everything: slips fixed / correct words broken, by how sure it has to be")
    margins = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0)
    typo = [k for k, i in enumerate(items) if i["slip"]]
    fine = [k for k, i in enumerate(items) if not i["slip"] and same(i["typed"], i["truth"])]
    print(f"{'':26}" + "".join(f"{m:>15}" for m in margins))
    print(f"{'today, best language':26}{sum(today[k] for k in typo) / len(typo):8.1%}/{1 - sum(today[k] for k in fine) / len(fine):.2%}")
    for name, lp_of in report.judges.items():
        row = []
        for m in margins:
            ok = [same(choose(i, lp_of(i), 0.6 if name in report.nexts else 0.8, m)[0], i["truth"]) for i in items]
            row.append(f"{sum(ok[k] for k in typo) / len(typo):8.1%}/{1 - sum(ok[k] for k in fine) / len(fine):.2%}")
        print(f"{name:26}" + " ".join(row))
    print("\nIntended word within reach (typed word plus three offers), slips only")
    slips = [k for k, i in enumerate(items) if i["slip"]]
    def offered(strip):
        return "  ".join(f"{g} {sum(any(same(w, items[k]['truth']) for w in strip(k)) for k in slips if items[k]['group'] == g) / sum(1 for k in slips if items[k]['group'] == g):6.1%}" for g in GROUPS)
    print(f"{'today, best language':26}{offered(lambda k: engine_strip(items[k], 'de' if items[k]['group'] == 'de' else 'en'))}")
    for name, strips in report.strips.items():
        print(f"{name:26}{offered(lambda k: [w for w in strips[k] if not same(w, items[k]['typed'])][:3])}")

    print("\nNext word among the first three offers")
    points = {(i["sentence"], i["context"], i["truth"], i["group"]) for i in items if i["context"]}
    grams = {l: bigrams(folder, l) for l in LANGS}
    def hits(offer):
        return "  ".join(f"{g} {sum(any(same(w, t) for w in offer(c, g)[:3]) for _, c, t, gg in points if gg == g) / sum(1 for p in points if p[3] == g):6.1%}" for g in GROUPS)
    print(f"{'today, best language':26}{hits(lambda c, g: grams['de' if g == 'de' else 'en'].get(c.split()[-1].lower(), []))}")
    for name, nexts in report.nexts.items():
        print(f"{name:26}{hits(lambda c, g: nexts[c])}")


report.nexts, report.strips, report.judges = {}, {}, {}


def bigrams(folder, lang):
    bundled = pathlib.Path(__file__).parents[2] / f"app/src/main/assets/ime/dict/{lang}_bigrams.txt"
    path = bundled if bundled.exists() else folder / "dicts" / f"{lang}_bigrams.txt"
    out = collections.defaultdict(list)
    for line in open(path):
        key, count = line.rstrip("\n").split("\t")
        a, _, b = key.partition(" ")
        out[a].append((-int(count), b))
    return {a: [w for _, w in sorted(v)[:3]] for a, v in out.items()}


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[2])
    contexts(folder) if sys.argv[1] == "contexts" else report(folder, sys.argv[3:])
