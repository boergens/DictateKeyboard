#!/usr/bin/env python3
"""Picks the sentences the app's benchmark types, with the candidates the correction engine had for each word.

    make_benchmark.py <folder with items.jsonl> > app/src/main/assets/llm/benchmark.json
"""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import evaluate

SENTENCES = (0, 5, 11, 32, 36, 43, 52, 56, 63, 72, 1000, 1005)

items = [i for i in evaluate.load(pathlib.Path(sys.argv[1])) if i["seed"] == 0 and i["sentence"] in SENTENCES]
out = []
for number in SENTENCES:
    words = []
    for i in (i for i in items if i["sentence"] == number):
        candidates = sorted(evaluate.pool(i), key=lambda w: w != i["truth"])
        if i["truth"] not in candidates:
            candidates = [i["truth"]] + candidates
        # The context is what stands before the word, in full: a word nobody can mistype is not in the list.
        words.append({"before": i["context"], "word": i["truth"], "candidates": candidates[:evaluate.KEEP]})
    out.append(words)
json.dump({"sentences": out}, sys.stdout, ensure_ascii=False, separators=(",", ":"))
