#!/usr/bin/env python3
"""fnfl-speculative TASK A: draft-subset coverage audit (CPU-only, no GPU, no inference).

Question: the MTP draft head only knows a 65,536-ID subset of the 248,320-ID vocabulary
(fn/model/draft.h:85-91 @8d20584). A target-preferred token outside the subset is a hard chain
break (T0: the argmatch at fn/kernels/samp/samp.cu:2097 can never fire for it; T>0: q(x)=0 per
fn/kernels/samp/samp_ref.cpp:279 so the token lives only in the residual, samp_ref.cpp:296/325).
This audit measures what fraction of real traffic tokens the subset can ever draft.

Modes:
  --subset PATH        subset file (default: the prod one, models/draft-vocab-...txt). ALWAYS analyzed.
  --server URL         tokenization via the live server's POST /tokenize (tools/server/server.cpp:249).
                       One request at a time, --sleep between, --max-requests cap (w203-era precedent).
  --tokenizer DIR      offline tokenization via HF transformers AutoTokenizer (needs transformers;
                       NOT imported unless this flag is given).
  --input FILE...      corpus files: plain text (one sample per file, or per line with --per-line),
                       or .jsonl with prompt/content/messages keys.
  --windows GLOB       harvest "prompt":"..." strings from window scripts/logs (best-effort regex).

Outputs (in --out): subset_composition.json, coverage.json, coverage.tsv, out_of_subset.tsv.
Exit codes: 0 ok; 2 bad subset file; 3 no tokenizer route.
"""
import argparse, collections, glob, json, os, re, sys, time, urllib.request

DEFAULT_SUBSET = os.path.expanduser("~/workspace/llms/forks/fnfl-v100/models/draft-vocab-qwen3.8-flash-next.txt")
N_VOCAB, N_SUBSET = 248320, 65536                      # fn/kernels/head/head.h constants (STATUS.md §5.2)
BANDS = [("short", 0, 301), ("mid", 301, 801), ("deep", 801, 1501), ("xdeep", 1501, 10**9)]  # tools/census/census.py:30-33

def load_subset(path):
    ids, seen = [], set()
    with open(path) as f:
        for tok in f.read().split():                       # whitespace-separated ints, as read_draft_subset (draft.cpp:1264)
            try: v = int(tok)
            except ValueError: return None, f"non-integer token {tok!r}"
            if v < 0 or v >= N_VOCAB: return None, f"ID {v} out of range [0,{N_VOCAB})"
            if v in seen: return None, f"repeated ID {v}"
            seen.add(v); ids.append(v)
    if len(ids) != N_SUBSET: return None, f"{len(ids)} IDs, need {N_SUBSET}"
    return set(ids), None

def composition(ids_set):
    ids = sorted(ids_set)
    runs, run_start, prev = [], None, None
    for v in ids:
        if prev is None or v != prev + 1:
            if run_start is not None: runs.append((run_start, prev))
            run_start = v
        prev = v
    if run_start is not None: runs.append((run_start, prev))
    buckets = collections.Counter(v // 10000 for v in ids)
    return {
        "n_ids": len(ids), "min_id": ids[0], "max_id": ids[-1],
        "sorted_on_disk": None,                           # filled by caller from the file order
        "contiguous_runs": len(runs), "max_run": max(((b - a + 1, a, b) for a, b in runs)),
        "runs_ge_50": sorted([ (a, b) for a, b in runs if b - a + 1 >= 50 ], key=lambda r: r[1]-r[0], reverse=True)[:12],
        "per_10k_bucket": {str(k): v for k, v in sorted(buckets.items())},
        "coverage_of_vocab": len(ids) / N_VOCAB,
    }

def harvest_corpus(args):
    samples = []
    for path in args.input:
        if path.endswith(".jsonl"):
            for line in open(path):
                line = line.strip()
                if not line: continue
                try: o = json.loads(line)
                except json.JSONDecodeError: continue
                for key in ("prompt", "content", "text"):
                    if isinstance(o.get(key), str): samples.append(o[key]); break
                else:
                    msgs = o.get("messages")
                    if isinstance(msgs, list):
                        samples.append("\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict)))
        else:
            text = open(path, errors="replace").read()
            samples.extend(text.split("\n\n") if args.per_line is False else text.split("\n"))
    if args.windows:
        pat = re.compile(r'\\"prompt\\":\\"([^"\\\\]{16,})\\"|"prompt": ?"([^"\\\\]{16,})"')
        for path in sorted(glob.glob(os.path.expanduser(args.windows))):
            try: text = open(path, errors="replace").read()
            except OSError: continue
            for m in pat.finditer(text):
                samples.append((m.group(1) or m.group(2)).replace("\\n", "\n"))
    return [s for s in samples if len(s.strip()) >= 8]

def tokenize_server(url, samples, sleep_s, max_req):
    n = 0
    for s in samples:
        if n >= max_req:
            print(f"[audit] request cap {max_req} reached", file=sys.stderr); break
        body = json.dumps({"content": s, "add_special": False}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/tokenize", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                toks = json.loads(r.read()).get("tokens")
        except Exception as e:
            print(f"[audit] /tokenize failed: {e}", file=sys.stderr); continue
        n += 1
        yield toks
        time.sleep(sleep_s)

def tokenize_offline(dirpath, samples):
    try:
        from transformers import AutoTokenizer   # only imported with --tokenizer (CPU route)
    except ImportError:
        sys.exit(3)
    tok = AutoTokenizer.from_pretrained(dirpath)
    for s in samples:
        yield tok(s, add_special_tokens=False)["input_ids"]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default=DEFAULT_SUBSET)
    ap.add_argument("--server", default=None, help="e.g. http://127.0.0.1:<port> (read-only /tokenize)")
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer dir for the offline route")
    ap.add_argument("--input", nargs="*", default=[])
    ap.add_argument("--windows", default=None, help="glob of window scripts to harvest prompt strings from")
    ap.add_argument("--per-line", action="store_true", help="plain-text inputs: one sample per line")
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--max-requests", type=int, default=200)
    ap.add_argument("--out", default=os.path.expanduser("<internal-notes>/out/subset-audit"))
    args = ap.parse_args()

    ids, err = load_subset(args.subset)
    if ids is None:
        sys.exit(f"[audit] subset invalid: {err}")
    with open(args.subset) as f:
        order = [int(x) for x in f.read().split()]
    comp = composition(ids)
    comp["sorted_on_disk"] = order == sorted(order)
    comp["first_line"], comp["last_line"] = order[0], order[-1]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "subset_composition.json"), "w") as f:
        json.dump(comp, f, indent=1)

    samples = harvest_corpus(args)
    if not samples:
        print("[audit] no corpus samples (use --input/--windows)", file=sys.stderr)
        sys.exit(0)
    if args.server: stream = tokenize_server(args.server, samples, args.sleep, args.max_requests)
    elif args.tokenizer: stream = tokenize_offline(args.tokenizer, samples)
    else: sys.exit(3)   # no tokenizer route: never guess tokenization

    tot = in_sub = 0
    per_sample = []
    band = {b[0]: [0, 0] for b in BANDS}
    out_ids = collections.Counter()
    for toks in stream:
        miss = [t for t in toks if t not in ids]
        tot += len(toks); in_sub += len(toks) - len(miss)
        out_ids.update(miss)
        per_sample.append((len(toks), len(toks) - len(miss)))
        for name, lo, hi in BANDS:
            if lo <= len(toks) < hi:
                band[name][0] += len(toks); band[name][1] += len(toks) - len(miss)
                break
    result = {
        "samples": len(per_sample), "tokens_total": tot, "tokens_in_subset": in_sub,
        "coverage": round(in_sub / tot, 4) if tot else None,
        "samples_full_coverage": sum(1 for a, b in per_sample if a and a == b),
        "per_band": {k: {"tokens": a, "in_subset": b, "coverage": round(b / a, 4) if a else None}
                     for k, (a, b) in band.items()},
        "top_out_of_subset": out_ids.most_common(60),
        "distinct_out_of_subset": len(out_ids),
        "route": "server /tokenize" if args.server else "offline transformers",
    }
    with open(os.path.join(args.out, "coverage.json"), "w") as f: json.dump(result, f, indent=1)
    with open(os.path.join(args.out, "coverage.tsv"), "w") as f:
        f.write("band\ttokens\tin_subset\tcoverage\n")
        for k, v in result["per_band"].items(): f.write(f"{k}\t{v['tokens']}\t{v['in_subset']}\t{v['coverage']}\n")
    with open(os.path.join(args.out, "out_of_subset.tsv"), "w") as f:
        f.write("id\tcount\n")
        for t, c in result["top_out_of_subset"]: f.write(f"{t}\t{c}\n")
    print(json.dumps({k: result[k] for k in ("samples", "tokens_total", "coverage", "distinct_out_of_subset")}, indent=1))
    print(f"[audit] wrote {args.out}/{{subset_composition,coverage}}.json coverage.tsv out_of_subset.tsv")

if __name__ == "__main__":
    main()
