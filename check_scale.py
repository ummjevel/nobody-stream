import glob, json, statistics as st
rows = {}
for f in sorted(glob.glob("results/exp-a-scale2-run*.json")):
    for e in json.load(open(f, encoding="utf-8")):
        rows.setdefault(e["sessions"], []).append(e)
print(f"{'sess':>5} {'ok':>7} {'audio_s':>8} {'rtf':>6} {'ttfa':>7} {'e2e':>7}")
for n, es in sorted(rows.items()):
    def lat(k):
        v = [e["latency_s"][k]["p50"] for e in es if k in e.get("latency_s", {})]
        return st.median(v) if v else float("nan")
    ok = st.median([e["ok"] for e in es]); fail = sum(e["failed"] for e in es)
    dur = st.median([e.get("audio_duration_s", 0) for e in es])
    print(f"{n:>5} {ok:>3.0f}/{n:<3} {dur:>8.2f} {lat('rtf'):>6.2f} {lat('tts_ttfa'):>7.2f} {lat('e2e_response'):>7.2f}"
          + (f"   실패누적 {fail}" if fail else ""))
