# FNFL prompt lookup (experimental)

Launch `llama-server` with `--fnfl-edit-lookup` to enable the short lookup path. Compare the **same** binary without the flag. Use a single slot, text-only greedy requests, no explicit reasoning token budget, and disable thinking in the chat template for the edit benchmarks. Keep the base/draft weights, MTP depth, and context the same. The `FNFL edit lookup:` request log reports rounds, proposals and accepted proposals. `--fnfl-check-state` additionally traces `kind lookup` and `d`/`a` counts; take timing with state checks off in both arms.

The committed prompt is indexed at request start. A match on the latest three tokens can propose 2–4 tokens from the prompt, favouring a forward cursor near the last accepted copy. The existing target verifier and MTP catch-up still run. Misses fall back to MTP; fewer than two accepted proposals back off for three rounds. Nothing is copied into the output without verification.

Opt in to native wide verification with `--fnfl-edit-burst` (implies short lookup). On compatible resident two-card single-slot greedy text, it tries one 48-row prefill burst per request, only after at least 12 verified contiguous copied tokens and with 47 source proposals available. A full hit publishes directly; a partial hit replays the accepted input prefix, then normal decoding resumes. The configurable 32–256-row scaling in [DankAttn](https://github.com/Dankpaws/DankAttn) is not implemented. Batch-shape numerical differences can still affect greedy decisions; this is experimental, not a guarantee of universal output parity.

On the short tuning fixtures, gated wide versus short-only preserved exact IDs and stop types across all 15 measured pairs. Markdown: 224.36 → 257.78 tok/s; YAML: 219.80 → 219.75; fresh prose: 144.22 → 144.15. Raw logs: `~/reports/fnfl-burst-ab-20261207-165316/`.

Held-out dual-V100 run (`fn/tools/test_burst_heldout.py`, `~/reports/fnfl-burst-heldout-20261207-170959/`): all 12 measured pairs matched token IDs, text and stop reason. The two exact documentation edits generated 1,155 and 836 tokens, gaining 0.9% and 1.5% decode throughput with one burst each. All four cached follow-ups per arm reused the committed prefix and completed identically. The stop string fired at output token 37, inside the wide step (started after output token 19); wall time regressed from 0.738 to 0.787 s because some verified rows were not needed. This supports keeping the feature opt-in, not enabling it by default.

Host-only matcher test from the repo root:

```sh
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -I. \
    fn/tools/edit_lookup_test.cpp -o "$TMPDIR/fnfl-edit-lookup-test"
"$TMPDIR/fnfl-edit-lookup-test"
```

GPU acceptance: compare exact token IDs, including after a rejected lookup, a cached follow-up and at EOG/token budget boundaries. Benchmark copy-heavy Markdown and YAML, a mixed rewrite, and a novel-output control. Record lookup acceptance, decode tokens/s and end-to-end time. Do not claim speedup or token parity until measured.

### Wide-path rollback reference

`python3 fn/tools/test_burst_checkpoint.py http://127.0.0.1:18098` exercises FNFL's existing checkpoint-and-replay over actual model state. It makes a clean completion, installs a deliberately wrong 16-token extension, then restores and replays the corrected prefix. The 0/8/15-token common-prefix cases must match the clean 24-token completion exactly; the corrected request logs must show checkpoint restores at 8192, 8192 and 8207. This is a rollback reference, not wide speculative decoding. Ares measured 190–209 ms to restore and replay in these cases, so reusing the whole public prefill transaction per rejected burst is not the intended serving design.

`FNFL_TEST_DISCARD_BURST=sweep` is an isolated diagnostics mode, not a serving option. It times throwaway 16/32/64/128/256-row forwards at a prefill chunk boundary, scores them with the tiled GPU head, and resets scratch without publishing. On Ares at depth 8192, the median forward-plus-score times were 113/123/160/253/410 ms (four measured repetitions after warm-up); same-request ordinary decode was 179 tok/s. Full-accept upper bounds were 141/261/399/505/625 tok/s, **before** acceptance policy, state publication, or partial-accept replay. Raw log: `~/reports/fnfl-burst-widths-20261207-155328.log`. This excludes 16 rows as a speed target on this workload and supports trying a 64-row transaction first; it does not establish a wide decode speedup.
