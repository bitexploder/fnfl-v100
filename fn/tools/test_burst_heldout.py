#!/usr/bin/env python3
"""Held-out documentation edits, stop string and cached continuation for FNFL burst A/B."""
import argparse
import json
import time
from pathlib import Path
from test_burst_checkpoint import post


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('url')
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    docs = Path(__file__).resolve().parents[2] / 'docs/fnfl'
    stop = 'CPU side'

    def render(doc, old, new):
        src = (docs / doc).read_text()[:3900].rsplit('\n\n', 1)[0]
        assert src.count(old) == 1
        text = ('Return only the supplied Markdown verbatim, except replace the exact phrase '
                f'{old!r} with {new!r}. Keep all Markdown and whitespace.\n\n' + src)
        prompt = post(args.url, '/apply-template', dict(messages=[dict(role='user', content=text)],
                      chat_template_kwargs=dict(enable_thinking=False)))['prompt']
        return post(args.url, '/tokenize', dict(content=prompt, add_special=True,
                                               parse_special=True))['tokens'], src.replace(old, new)

    def complete(name, rep, prompt, cache=False, n=1400, stops=None):
        req = dict(prompt=prompt, return_tokens=True, temperature=0, seed=42,
                   n_predict=n, cache_prompt=cache, stream=False)
        if stops:
            req['stop'] = stops
        start = time.monotonic()
        r = post(args.url, '/completion', req)
        if not r['tokens']:
            raise RuntimeError(f'{name}: no emitted IDs')
        row = dict(case=name, rep=rep, prompt=prompt, tokens=r['tokens'], stop=r['stop_type'],
                   stop_word=r.get('stopping_word', ''), content=r['content'],
                   decode=r['timings']['predicted_per_second'], wall=time.monotonic()-start)
        return row

    build, expected = render('build.md', '**Ninja** (1.13.2 tested).', '**Ninja** (1.14.0 tested).')
    server, expected_server = render('server.md', 'uses CUDA devices 0 and 1', 'uses the first two visible CUDA devices')
    marker = 'unique cached assistant boundary 7fb09'
    rendered = post(args.url, '/apply-template', dict(messages=[dict(role='user', content='First request.'),
                    dict(role='assistant', content=marker),
                    dict(role='user', content='What Ninja version is tested? Answer in a sentence.')],
                    chat_template_kwargs=dict(enable_thinking=False)))['prompt']
    suffix = post(args.url, '/tokenize', dict(content=rendered.split(marker, 1)[1], add_special=False,
                                            parse_special=True))['tokens']
    rows = []
    for rep in range(4):
        a = complete('long-build', rep, build)
        if a['stop'] != 'eos' or suffix[0] != a['tokens'][-1]:
            raise RuntimeError('template does not begin its continuation with the prior assistant EOG')
        b = complete('cached-followup', rep, build + a['tokens'][:-1] + suffix, cache=True, n=32)
        if len(b['tokens']) < 2:
            raise RuntimeError('cached follow-up must exercise decode, not only bootstrap')
        c = complete('long-server', rep, server)
        d = complete('stop-string', rep, build, stops=[stop])
        if d['stop'] != 'word' or d['stop_word'] != stop or stop in d['content']:
            raise RuntimeError(f'stop string did not end generation: {d["stop"]!r} {d["stop_word"]!r}')
        a['exact_edit'] = a['content'].strip() == expected.strip()
        c['exact_edit'] = c['content'].strip() == expected_server.strip()
        if rep:
            rows.extend((a,b,c,d))
    with args.output.open('x') as f:
        json.dump(rows, f)
    print(f'{len(rows)} measured requests: {args.output}')


if __name__ == '__main__':
    main()
