#!/usr/bin/env python3
"""Drive the SIMH VAX console over its telnet port.

Usage:
  vaxcon.py [-p PORT] [-s TEXT] [-e REGEX] [-t SECONDS] [-n]

  -s TEXT    send TEXT followed by CR (use -n to omit the CR; \\r, \\n, \\x03 escapes work)
  -e REGEX   wait until REGEX appears in output received after connecting/sending
  -t SECS    give up waiting after SECS (default 60); exit status 2 on timeout
  --raw      send TEXT exactly (no escape processing)

Prints only output that arrives after the send (SIMH replays its buffer on
connect; that replay is discarded). With no -e, collects output for -t seconds.
"""
import argparse, re, socket, sys, time

IAC, DONT, DO, WONT, WILL, SB, SE = 255, 254, 253, 252, 251, 250, 240

def strip_telnet(buf, sock):
    out, i = bytearray(), 0
    while i < len(buf):
        b = buf[i]
        if b != IAC:
            out.append(b); i += 1; continue
        if i + 1 >= len(buf):
            break
        cmd = buf[i + 1]
        if cmd in (DO, DONT, WILL, WONT) and i + 2 < len(buf):
            opt = buf[i + 2]
            # Accept SGA/ECHO/BINARY as SIMH offers them; refuse anything else.
            if cmd == DO:
                sock.sendall(bytes([IAC, WILL if opt in (0, 3) else WONT, opt]))
            elif cmd == WILL:
                sock.sendall(bytes([IAC, DO if opt in (0, 1, 3) else DONT, opt]))
            i += 3
        elif cmd == SB:
            j = buf.find(bytes([IAC, SE]), i)
            i = len(buf) if j < 0 else j + 2
        elif cmd == IAC:
            out.append(IAC); i += 2
        else:
            i += 2
    return bytes(out)

def recv_for(sock, secs):
    data, end = b'', time.time() + secs
    while time.time() < end:
        sock.settimeout(max(0.05, end - time.time()))
        try:
            chunk = sock.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        data += strip_telnet(chunk, sock)
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-p', '--port', type=int, default=2300)
    ap.add_argument('-s', '--send')
    ap.add_argument('-n', '--no-cr', action='store_true')
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('-e', '--expect')
    ap.add_argument('-t', '--timeout', type=float, default=60)
    a = ap.parse_args()

    sock = socket.create_connection(('127.0.0.1', a.port), timeout=10)
    recv_for(sock, 1.5)                      # discard buffered replay + negotiation
    if a.send is not None:
        text = a.send if a.raw else a.send.encode().decode('unicode_escape')
        if not a.no_cr:
            text += '\r'
        for ch in text.encode('latin-1'):    # pace input; VMS console is a slow UART
            sock.sendall(bytes([ch]))
            time.sleep(0.01)
    pat = re.compile(a.expect.encode()) if a.expect else None
    out, end, rc = b'', time.time() + a.timeout, 0
    while time.time() < end:
        out += recv_for(sock, 0.5)
        if pat and pat.search(out):
            out += recv_for(sock, 0.3)
            break
    else:
        rc = 2 if pat else 0
    sock.close()
    sys.stdout.write(out.decode('latin-1').replace('\r', ''))
    if rc:
        sys.stdout.write(f"\n[vaxcon: timed out waiting for {a.expect!r}]\n")
    sys.exit(rc)

if __name__ == '__main__':
    main()
