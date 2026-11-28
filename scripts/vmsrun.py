#!/usr/bin/env python3
"""Log in to a VMS system over telnet, run DCL commands, log out.

Usage: VMS_PASSWORD=... vmsrun.py [-H HOST] [-P PORT] [-u USER] [-t SECS] COMMAND...

Each COMMAND is sent in turn; output is printed until the next DCL "$ " prompt
(or the timeout, per command).  Exit status 2 if any command timed out.
"""
import argparse, os, re, socket, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaxcon import recv_for

PROMPT = rb'[\r\n][\r\n\x00 ]*\$ *$'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-H', '--host', default='192.168.65.148')
    ap.add_argument('-P', '--port', type=int, default=23)
    ap.add_argument('-u', '--user', default='CLAUDE')
    ap.add_argument('-t', '--timeout', type=float, default=600)
    ap.add_argument('commands', nargs='+')
    a = ap.parse_args()
    pw = os.environ.get('VMS_PASSWORD')
    if not pw:
        sys.exit('set VMS_PASSWORD')
    s = socket.create_connection((a.host, a.port), timeout=15)

    def send(text, pat, to, show=True):
        if text is not None:
            for ch in (text + '\r').encode('latin-1'):
                s.sendall(bytes([ch])); time.sleep(0.005)
        out, end = b'', time.time() + to
        while time.time() < end:
            out += recv_for(s, 0.5)
            if re.search(pat, out):
                break
        else:
            if show:
                sys.stdout.write(out.decode('latin-1').replace('\r', ''))
            return False
        if show:
            sys.stdout.write(out.decode('latin-1').replace('\r', ''))
            sys.stdout.flush()
        return True

    dbg = bool(os.environ.get('VMSRUN_DEBUG'))
    if not send(None, rb'Username: *$', 30, dbg) or not send(a.user, rb'Password: *$', 30, dbg) \
            or not send(pw, PROMPT, 120, dbg):
        sys.exit('login failed')
    send('SET TERMINAL/WIDTH=255/NOWRAP/PAGE=0', PROMPT, 30, False)
    rc = 0
    for c in a.commands:
        if not send(c, PROMPT, a.timeout):
            print(f'\n[vmsrun: timed out on {c!r}]'); rc = 2
            break
    send('LOGOUT', rb'logged out', 20, False)
    s.close()
    sys.exit(rc)

if __name__ == '__main__':
    main()
