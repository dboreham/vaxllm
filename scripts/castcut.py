#!/usr/bin/env python3
"""Compress the waiting in an asciinema v2 cast before rendering it to a GIF.

Usage: castcut.py IN.cast OUT.cast [--idle 1.5] [--slow-idle 0.35] [--slow-after TEXT]

Every pause longer than --idle seconds is cut to --idle.  After the first output containing
--slow-after (default: the LARGE model's command line), pauses are cut to --slow-idle
instead, so a model producing one token every few seconds streams briskly.
"""
import argparse, json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--idle', type=float, default=1.5)
    ap.add_argument('--slow-idle', type=float, default=0.35)
    ap.add_argument('--slow-after', default='DEMO LARGE')
    ap.add_argument('--slow-until', default='tok/s')
    a = ap.parse_args()
    with open(a.inp) as f:
        header = json.loads(f.readline())
        events = [json.loads(l) for l in f if l.strip()]
    out, t_in, t_out, slow, buf = [], 0.0, 0.0, False, ''
    for t, kind, data in events:
        cap = a.slow_idle if slow else a.idle
        t_out += min(t - t_in, cap)
        t_in = t
        out.append([round(t_out, 3), kind, data])
        buf = (buf + data)[-200:]
        if not slow and a.slow_after in buf:
            slow, buf = True, ''
        elif slow and a.slow_until in buf:
            slow, buf = False, ''
    with open(a.out, 'w') as f:
        f.write(json.dumps(header) + '\n')
        for e in out:
            f.write(json.dumps(e) + '\n')
    print(f'{events[-1][0]:.0f} s -> {out[-1][0]:.0f} s')

if __name__ == '__main__':
    main()
