#!/usr/bin/env python3
"""Quantize a llama2.c float checkpoint (legacy "version 0" .bin) to the VQ8 int8 format
read by src/vaxrun.c.

Usage: quantize.py IN.bin OUT.vq8 [-g GROUP_SIZE]

VQ8 layout (all little-endian; floats are IEEE-754, converted to VAX F_floating on load):
  int32 magic 0x31385156 ("VQ81"), int32 group_size,
  int32 dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len,
  int32 shared_classifier (1: classifier == token embedding)
  float rms_att[n_layers*dim], rms_ffn[n_layers*dim], rms_final[dim]
  quantized tensors, in order: tok_emb, wq, wk, wv, wo, w1, w2, w3, [wcls if not shared]
Each quantized tensor is a stack of rows of length n (the input dimension).  Every row is
split into groups of group_size (the last group of a row may be shorter), each with one
scale = max|w|/127.  Stored as: int8 q[rows*n], then float s[rows*ceil(n/group_size)].
Each layer-stacked tensor (wq etc.) is written as one tensor of n_layers*d rows.
"""
import argparse, struct, sys
import numpy as np

MAGIC = 0x31385156

def quantize_rows(w, gs):
    rows, n = w.shape
    ng = -(-n // gs)
    pad = ng * gs - n
    wp = np.pad(w, ((0, 0), (0, pad))).reshape(rows, ng, gs)
    scale = np.abs(wp).max(axis=2) / 127.0
    safe = np.where(scale == 0, 1.0, scale)
    q = np.round(wp / safe[:, :, None]).clip(-127, 127).astype(np.int8)
    q = q.reshape(rows, ng * gs)[:, :n]
    deq = (q.reshape(rows, n).astype(np.float32)
           * np.repeat(scale, gs, axis=1)[:, :n].astype(np.float32))
    err = np.abs(deq - w).max()
    return q, scale.astype(np.float32), err

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('-g', '--group-size', type=int, default=64)
    a = ap.parse_args()
    gs = a.group_size

    raw = open(a.inp, 'rb').read()
    dim, hidden, nl, nh, nkv, vocab, seq = struct.unpack('<7i', raw[:28])
    shared = vocab > 0
    vocab = abs(vocab)
    f = np.frombuffer(raw, dtype='<f4', offset=28)
    hs = dim // nh
    kvd = dim * nkv // nh
    off = 0
    def take(*shape):
        nonlocal off
        size = int(np.prod(shape))
        t = f[off:off + size].reshape(shape)
        off += size
        return t
    emb = take(vocab, dim)
    rms_att = take(nl, dim)
    wq = take(nl * dim, dim)
    wk = take(nl * kvd, dim)
    wv = take(nl * kvd, dim)
    wo = take(nl * dim, dim)
    rms_ffn = take(nl, dim)
    w1 = take(nl * hidden, dim)
    w2 = take(nl * dim, hidden)
    w3 = take(nl * hidden, dim)
    rms_final = take(dim)
    take(seq * hs // 2); take(seq * hs // 2)        # legacy RoPE tables
    wcls = emb if shared else take(vocab, dim)

    with open(a.out, 'wb') as o:
        o.write(struct.pack('<10i', MAGIC, gs, dim, hidden, nl, nh, nkv, vocab, seq, int(shared)))
        for t in (rms_att, rms_ffn, rms_final):
            o.write(t.astype('<f4').tobytes())
        tensors = [('tok_emb', emb), ('wq', wq), ('wk', wk), ('wv', wv), ('wo', wo),
                   ('w1', w1), ('w2', w2), ('w3', w3)]
        if not shared:
            tensors.append(('wcls', wcls))
        for name, t in tensors:
            q, s, err = quantize_rows(np.asarray(t, dtype=np.float32), gs)
            o.write(q.tobytes()); o.write(s.astype('<f4').tobytes())
            print(f"{name:8s} {t.shape[0]:6d}x{t.shape[1]:<5d} max abs err {err:.5f}", file=sys.stderr)
    print(f"wrote {a.out}: dim={dim} hidden={hidden} layers={nl} vocab={vocab} gs={gs} shared={shared}",
          file=sys.stderr)

if __name__ == '__main__':
    main()
