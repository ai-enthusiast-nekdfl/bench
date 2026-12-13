"""Score run_hb.py output the way HomeBench code/eval.py does: EM + multiset P/R/F1."""
import collections, json, re, sys


def items(text, lenient):
    if not lenient:  # HomeBench: content of {...} split on commas
        m = re.findall(r"\{(.*?)\}", text, re.S) if "{" in text else [text.replace("'''", "")]
        return collections.Counter(t for c in m for t in c.replace(" ", "").replace("\n", "").split(",") if t)
    # lenient: ignore braces/quotes, accept ; and newlines as separators
    t = re.sub(r"[{}\"`]|'''", " ", text)
    return collections.Counter(x for x in re.split(r"[,;\n]", t.replace(" ", "")) if x)


for path, lenient in [(p, l) for p in sys.argv[1:] for l in (False, True)]:
    rows = [json.loads(l) for l in open(path)]
    agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # n, em, tp, npred, ngold
    for r in rows:
        g, p = items(r["gold"], False), items(r["pred"], lenient)
        tp = sum((g & p).values())
        for k in (r["group"], "ALL"):
            a = agg[k]
            a[0] += 1; a[1] += g == p; a[2] += tp; a[3] += sum(p.values()); a[4] += sum(g.values())
    print(f"\n## {path} ({'lenient' if lenient else 'strict'})")
    print(f"{'group':24} {'n':>5} {'EM%':>6} {'P%':>6} {'R%':>6} {'F1%':>6}")
    for k in sorted(agg, key=lambda k: (k == "ALL", k)):
        n, em, tp, np_, ng = agg[k]
        P = tp / np_ if np_ else 0; R = tp / ng if ng else 0
        F = 2 * P * R / (P + R) if P + R else 0
        print(f"{k:24} {n:5} {100*em/n:6.1f} {100*P:6.1f} {100*R:6.1f} {100*F:6.1f}")
