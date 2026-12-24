#!/usr/bin/env python3
"""Where somebody really hits the keys, from a raw recording (Settings > Typing > Raw recording > Save a copy).

    aim.py <typing-....zip> [fewest presses for a key to be shown]

For every letter: how far from the middle of its key the presses that were meant for it came down, and how much
they scatter, in widths of a key. Meant is what the word became, not what was hit, or every miss would count for the
wrong key. Words that were taken back or have another number of letters than presses are left out. The keyboard has
other keys folded and unfolded, so each layout has a table of its own.
"""
import collections, gzip, io, json, math, sys, unicodedata, zipfile


def lines(path):
    with zipfile.ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if ".jsonl" in n):
            data = archive.read(name)
            for line in io.BytesIO(gzip.decompress(data) if name.endswith(".gz") else data):
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {"e": "broken"}      # the end of the app, in the middle of a line


def plain(char):
    return unicodedata.normalize("NFD", char)[0].lower()


def main():
    fewest = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    count, layout, places = collections.Counter(), None, {}
    presses = collections.defaultdict(lambda: collections.defaultdict(list))
    words, last = [], None
    for line in lines(sys.argv[1]):
        count[line["e"]] += 1
        if line["e"] == "keys":
            letters = {chr(k[0]).lower(): k for k in line["keys"] if k[0] > 32 and chr(k[0]).isalpha()}
            if not letters:
                continue
            unit = next(k[3] for k in line["keys"] if k[0] >= 32)      # as KeyProximityInfo has it
            right = max(k[1] + k[3] for k in line["keys"])
            split = "q" in letters and "p" in letters and letters["p"][1] - letters["q"][1] > 11.5 * unit
            layout = f"{'split' if split else 'whole'}, {right:.0f} pixels wide"
            places[layout] = {c: ((k[1] + k[3] / 2) / unit, (k[2] + k[4] / 2) / unit) for c, k in letters.items()}
        elif line["e"] == "word" and layout:
            last = [line, layout]
            words.append(last)
        elif line["e"] == "undone" and last:
            last[1] = None
        elif line["e"] == "improved" and last:
            last[0]["result"] = line["to"]
    for word, layout in words:
        result = [c for c in word["result"] if c not in "'’"]
        if layout is None or len(result) != len(word["presses"]) or " " in word["typed"]:
            continue
        for char, (x, y, *_) in zip(result, word["presses"]):
            place = places[layout].get(plain(char))
            if place and x is not None:
                presses[layout][plain(char)].append((x - place[0], y - place[1]))
    print(", ".join(f"{n} {e}" for e, n in count.most_common()))
    for layout, keys in presses.items():
        total = [p for all in keys.values() for p in all]
        mean = [sum(p[i] for p in total) / len(total) for i in (0, 1)]
        print(f"\n{layout}: {len(total)} presses; all keys together {mean[0]:+.2f} right, {mean[1]:+.2f} down")
        print(f"{'key':>4} {'presses':>8} {'right':>7} {'down':>7} {'scatter':>8}   (± is what chance alone may do)")
        for char, all in sorted(keys.items(), key=lambda k: -math.hypot(*(sum(p[i] for p in k[1]) / len(k[1]) for i in (0, 1)))):
            n = len(all)
            if n < fewest:
                continue
            m = [sum(p[i] for p in all) / n for i in (0, 1)]
            s = math.sqrt(sum((p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2 for p in all) / (2 * n - 2))
            sure = 2 * s / math.sqrt(n)
            print(f"{char:>4} {n:>8} {m[0]:>+7.2f} {m[1]:>+7.2f} {s:>8.2f}   ±{sure:.2f}{'  off centre' if math.hypot(*m) > 1.5 * sure and math.hypot(*m) > 0.05 else ''}")


main()
