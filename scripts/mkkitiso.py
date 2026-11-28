#!/usr/bin/env python3
"""Pack VMS kit files into an ISO 9660 (level 1) CD image that OpenVMS VAX can MOUNT.

Usage: mkkitiso.py OUTPUT.iso KITDIR [KITDIR ...]

Each KITDIR (e.g. kits/disk3/cc064) becomes a top-level directory named after it,
holding the files from its kit/ subdirectory. Level 1 only allows 8.3 names, so
long names are shortened and MANIFEST.TXT records the original names so they can
be renamed back on VMS (PCSI requires its exact kit file name).
"""
import io, os, re, sys
import pycdlib

def short(name, used):
    stem, _, ext = name.upper().rpartition('.') if '.' in name else (name.upper(), '', '')
    clean = lambda s: re.sub(r'[^A-Z0-9_]', '_', s)
    stem, ext = clean(stem)[:8], clean(ext)[:3]
    cand, n = stem, 1
    while f"{cand}.{ext}" in used:
        cand = f"{stem[:6]}{n:02d}"; n += 1
    used.add(f"{cand}.{ext}")
    return f"{cand}.{ext}"

def main(out, kitdirs):
    iso = pycdlib.PyCdlib()
    iso.new(interchange_level=1, vol_ident='VAXKITS')
    manifest = []
    for kd in kitdirs:
        kname = re.sub(r'[^A-Z0-9_]', '_', os.path.basename(kd.rstrip('/')).upper())[:8]
        src = os.path.join(kd, 'kit') if os.path.isdir(os.path.join(kd, 'kit')) else kd
        iso.add_directory(f'/{kname}')
        used = set()
        for f in sorted(os.listdir(src)):
            p = os.path.join(src, f)
            if not os.path.isfile(p):
                continue
            s = short(f, used)
            iso.add_file(p, f'/{kname}/{s};1')
            manifest.append(f"[{kname}]{s}  {f.upper()}  {os.path.getsize(p)}")
    data = ("\r\n".join(manifest) + "\r\n").encode()
    iso.add_fp(io.BytesIO(data), len(data), '/MANIFEST.TXT;1')
    iso.write(out)
    iso.close()
    print("\n".join(manifest))

if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
