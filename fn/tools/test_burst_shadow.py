#!/usr/bin/env python3
"""Compare prefill GPU predictions with decode at a real 16-row trial boundary.

Run with FNFL_TEST_PREFILL_ROWS=1 and FNFL_TEST_PREFILL_TRACE=1, single slot.
The fixture file is a capture from the same model with edit lookup disabled.
This test feeds a trial as a prompt; it does not mutate live decode state.
"""
import argparse
import json
from pathlib import Path
from test_burst_checkpoint import post


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('url')
    ap.add_argument('reference', type=Path)
    ap.add_argument('log', type=Path)
    args = ap.parse_args()
    marker = 'FNFL prefill head trace: '
    cases = [r for r in json.loads(args.reference.read_text()) if r['rep'] == 1]
    if not cases:
        raise RuntimeError('reference has no cases')
    for fixture in cases:
        prompt, ref = fixture['prompt'], fixture['tokens']
        if len(ref) < 17:
            raise RuntimeError('reference has too few output tokens')
        for keep in (0, 8, 15):
            trial = ref[:17]
            j = keep + 1
            trial[j] = next(token for token in prompt if token != ref[j])
            with args.log.open() as log:
                log.seek(0, 2)
                post(args.url, '/completion', dict(prompt=prompt + trial, temperature=0, seed=42,
                     n_predict=1, cache_prompt=False, stream=False))
                lines = [line for line in log if line.startswith(marker)]
            traces = [list(map(int, line[len(marker):].split())) for line in lines]
            candidates = [trace[1:] for trace in traces if trace[0] == len(prompt)]
            if len(candidates) != 1 or len(candidates[0]) != 16:
                raise RuntimeError(f'{fixture["case"]}: missing sixteen-row GPU trace')
            pred = candidates[0]
            accepted = next((i for i, (a, b) in enumerate(zip(pred, trial[1:16])) if a != b), 15)
            parity = accepted == keep and pred[:keep + 1] == ref[1:keep + 2]
            print(json.dumps(dict(case=fixture['case'], accepted=accepted, expected=keep, parity=parity)), flush=True)
            if not parity:
                raise RuntimeError(f'{fixture["case"]}: prefill/decode disagreement before the trial cut')


if __name__ == '__main__':
    main()
