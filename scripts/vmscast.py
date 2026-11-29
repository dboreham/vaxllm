#!/usr/bin/env python3
"""Record a scripted VMS telnet session as an asciinema v2 cast (for turning into a GIF).

Usage: VMS_PASSWORD=... vmscast.py OUT.cast [-H HOST] [-P PORT] [-u USER] [--large]

Logs in, runs the vaxllm demo (one-shot SMALL, a couple of story turns, optionally a short
LARGE run) and logs out, typing at human speed.  Everything the VAX sends is recorded with
its real timing; compress the waits afterwards, e.g.
  agg --idle-time-limit 1 --speed 1.5 OUT.cast OUT.gif
"""
import argparse, json, os, re, socket, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaxcon import strip_telnet

PROMPT = rb'[\r\n][\r\n\x00 ]*\$ *$'
STORY_PROMPT = rb'\n> $'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('-H', '--host', default='127.0.0.1')
    ap.add_argument('-P', '--port', type=int, default=2323)
    ap.add_argument('-u', '--user', default='DEMO')
    ap.add_argument('--large', action='store_true', help='also run a short stories42M generation')
    ap.add_argument('--cols', type=int, default=80)
    ap.add_argument('--rows', type=int, default=24)
    a = ap.parse_args()
    pw = os.environ.get('VMS_PASSWORD') or sys.exit('set VMS_PASSWORD')

    s = socket.create_connection((a.host, a.port), timeout=15)
    t0 = time.time()
    events, seen = [], b''

    def pump(secs):
        """Receive for up to secs, recording output; returns the new bytes."""
        nonlocal seen
        got, end = b'', time.time() + secs
        while time.time() < end:
            s.settimeout(max(0.02, min(0.1, end - time.time())))
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            data = strip_telnet(chunk, s).replace(b'\x00', b'')
            if data:
                events.append([round(time.time() - t0, 3), 'o', data.decode('latin-1')])
                sys.stdout.write(data.decode('latin-1')); sys.stdout.flush()
                got += data
            seen += data
        return got

    def wait(pat, to):
        nonlocal seen
        seen, end = b'', time.time() + to
        while time.time() < end:
            pump(0.2)
            if re.search(pat, seen):
                return
        sys.exit(f'\n[vmscast: timed out waiting for {pat!r}]')

    def typ(text, cps=9.0, pause=0.6):
        time.sleep(pause)
        for ch in text:
            s.sendall(ch.encode('latin-1'))
            pump(1.0 / cps)
        pump(0.35)
        s.sendall(b'\r')

    wait(rb'Username: *$', 30)
    typ(a.user, pause=1.0)
    wait(rb'Password: *$', 30)
    time.sleep(0.8)
    s.sendall(pw.encode() + b'\r')          # not echoed, not recorded
    wait(PROMPT, 60)
    typ('@DEMO SMALL "Once upon a time" 160', pause=1.5)
    wait(PROMPT, 300)
    typ('@STORY SMALL', pause=2.0)
    wait(STORY_PROMPT, 120)
    typ('Tom found a tiny dragon in the garden.', pause=1.5)
    wait(STORY_PROMPT, 300)
    typ('', pause=1.5)                          # let the VAX carry on alone
    wait(STORY_PROMPT, 300)
    typ('The dragon was hungry.', pause=1.5)
    wait(STORY_PROMPT, 300)
    typ('QUIT', pause=1.5)
    wait(PROMPT, 60)
    if a.large:
        typ('@DEMO LARGE "Once upon a time" 40', pause=2.0)
        wait(PROMPT, 3600)
    typ('LOGOUT', pause=2.0)
    wait(rb'logged out', 30)
    pump(1.0)
    s.close()

    with open(a.out, 'w') as f:
        f.write(json.dumps({'version': 2, 'width': a.cols, 'height': a.rows,
                            'timestamp': int(t0), 'env': {'TERM': 'vt100'}}) + '\n')
        for e in events:
            f.write(json.dumps(e) + '\n')
    print(f'\n[vmscast: {len(events)} events, {events[-1][0]:.0f} s -> {a.out}]')

if __name__ == '__main__':
    main()
