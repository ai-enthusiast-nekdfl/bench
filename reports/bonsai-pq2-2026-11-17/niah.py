"""Needle-in-a-haystack check for the long-context llama-server.

Builds a ~400k-token haystack from Python stdlib sources, hides four facts
at different depths and asks for each one. Same prefix every time, so after
the first request the server reuses the prompt cache.
"""
import glob, json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18094"
TARGET_CHARS = int(sys.argv[2]) if len(sys.argv) > 2 else 1_400_000

NEEDLES = [
    (0.05, "склад «Север»", "Секретный код склада «Север» — ЛИМОН-4821."),
    (0.30, "склад «Восток»", "Секретный код склада «Восток» — ФИАЛКА-7390."),
    (0.60, "склад «Юг»", "Секретный код склада «Юг» — КОМЕТА-1156."),
    (0.90, "склад «Запад»", "Секретный код склада «Запад» — ГРАНИТ-6043."),
]


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def haystack():
    text, n = [], 0
    for f in sorted(glob.glob("/usr/lib/python3.14/**/*.py", recursive=True)):
        if "/test" in f or "site-packages" in f:
            continue
        try:
            t = open(f, encoding="utf-8").read()
        except Exception:
            continue
        text.append(f"\n# ===== {f} =====\n{t}")
        n += len(text[-1])
        if n >= TARGET_CHARS:
            break
    s = "".join(text)[:TARGET_CHARS]
    for frac, _, fact in sorted(NEEDLES, reverse=True):
        i = s.rfind("\n", 0, int(len(s) * frac)) + 1
        s = s[:i] + f"# {fact}\n" + s[i:]
    return s


def main():
    hs = haystack()
    toks = post("/tokenize", {"content": hs})["tokens"]
    print("haystack tokens:", len(toks))
    for _, _, fact in NEEDLES:
        mark = fact.split("—")[1].strip()
        pos = len(post("/tokenize", {"content": hs[:hs.find(mark)]})["tokens"])
        print(f"  needle {mark} at token ~{pos}")
    questions = [(name, f"Какой секретный код у склада {name.split(' ', 1)[1]}? "
                  "Ответь только кодом.") for _, name, _ in NEEDLES]
    questions.append(("все", "Перечисли секретные коды всех складов, упомянутых в тексте, "
                      "в формате «склад: код»."))
    for name, q in questions:
        t = time.time()
        r = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content":
                          "Ниже исходники. Где-то в них спрятаны секретные коды складов.\n\n"
                          + hs + "\n\n" + q}],
            "max_tokens": 200, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ans = r["choices"][0]["message"].get("content", "").strip()
        tm = r.get("timings", {})
        print(json.dumps({"q": name, "answer": ans, "wall_s": round(time.time() - t, 1),
                          "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"),
                          "pp_tok_s": round(tm.get("prompt_per_second", 0), 1),
                          "tg_tok_s": round(tm.get("predicted_per_second", 0), 1)},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
