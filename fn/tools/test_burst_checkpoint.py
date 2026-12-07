#!/usr/bin/env python3
"""Verify real FNFL checkpoint replay after a deliberately wrong 16-token tail.

Run against an isolated single-slot FNFL server, without edit lookup or row tests.
Check its stderr for corrected-request restores at 8192, 8192 and 8207.
This exercises existing checkpoint/replay; it is not a wide decode benchmark.
"""
import argparse
import hashlib
import json
import urllib.request


def post(url, path, data):
    request = urllib.request.Request(url.rstrip('/') + path, data=json.dumps(data).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('url')
    args = cli.parse_args()

    def tokens(text):
        return post(args.url, '/tokenize', dict(content=text, add_special=False))['tokens']

    def complete(prompt, cached):
        result = post(args.url, '/completion', dict(prompt=prompt, return_tokens=True,
                      temperature=0, seed=42, n_predict=24, ignore_eos=True,
                      cache_prompt=cached, stream=False))
        ids = result['tokens']
        if len(ids) != 24 or len(ids) != result['timings']['predicted_n']:
            raise RuntimeError('incomplete token output')
        return ids, result['stop_type']

    corpus = '\n'.join(f'Entry {i}: Check the signed manifest and route this record to the archive.'
                       for i in range(750))
    prefix = tokens(corpus)[:8192]
    assert len(prefix) == 8192
    good = tokens('\nClose the record after checking the manifest and storing the receipt in the audit folder. Write a short summary of the procedure.')
    bad = tokens('\nLast winter the garden clock stopped ticking because a small bird left twigs between its wheels. Nobody noticed until Thursday.')
    if min(len(good), len(bad)) < 16:
        raise RuntimeError('tails too short')
    for keep in (0, 8, 15):
        wrong_token = next(x for x in bad if x != good[keep])
        proposal = good[:keep] + [wrong_token] + bad[:15 - keep]
        if len(proposal) != 16:
            raise RuntimeError('bad proposal length')
        expected = complete(prefix + good, False)
        complete(prefix + proposal, True)
        actual = complete(prefix + good, True)
        if actual != expected:
            raise RuntimeError(f'accepted={keep}: replay differs from clean run')
        digest = hashlib.sha256(json.dumps(actual[0], separators=(',', ':')).encode()).hexdigest()
        print(json.dumps(dict(common_proposal_tokens=keep, proposal_tokens=16,
                              output_tokens=len(actual[0]), stop=actual[1], parity=True, sha256=digest)), flush=True)


if __name__ == '__main__':
    main()
