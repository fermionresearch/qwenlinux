#!/usr/bin/env python3
"""Export Karpathy's official stories260K.bin + tok512.bin into a pure-integer Q4_0 (INT4)
2-weights-per-byte binary (`stories260K_q4.bin`, ~155 KB) for ultra-fast MUL-free
2-column LUT RV32I execution inside Linux 6.1.14 inside Qwen/Qwen3.5-0.8B weights!"""
import os
import struct
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
raw = open(f"{BASE}/stories260K.bin", "rb").read()
dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("<7i", raw[:28])
vocab_size = abs(vocab_size)
hd = dim // n_heads
kv_dim = (dim * n_kv_heads) // n_heads
MAX_SEQ = 32

traw = open(f"{BASE}/tok512.bin", "rb").read()
p = 4
vocab = []
for _ in range(vocab_size):
    _, slen = struct.unpack("<fi", traw[p:p+8])
    p += 8
    vocab.append(traw[p:p+slen])
    p += slen

w = np.frombuffer(raw[28:], dtype=np.float32)
off = 0
def take(shape):
    global off
    n = int(np.prod(shape))
    arr = w[off:off+n].reshape(shape)
    off += n
    return arr

tok_emb   = take((vocab_size, dim))
rms_att   = take((n_layers, dim))
wq        = take((n_layers, dim, dim))
wk        = take((n_layers, kv_dim, dim))
wv        = take((n_layers, kv_dim, dim))
wo        = take((n_layers, dim, dim))
rms_ffn   = take((n_layers, dim))
w1        = take((n_layers, hidden_dim, dim))
w2        = take((n_layers, dim, hidden_dim))
w3        = take((n_layers, hidden_dim, dim))
rms_final = take((dim,))

def to_q16(x):
    return np.round(x * 65536.0).astype(np.int32)

# Q4_0 symmetric per-row quantization: w in [-7, +7], bias +8 -> nibble in [1, 15]
# Packed 2 weights per byte: byte = ((w0 + 8) << 4) | (w1 + 8)
def qrow_q4(M):
    mx = np.max(np.abs(M), axis=-1)
    s = np.where(mx > 0, mx / 7.0, 1.0)
    q = np.clip(np.round(M / s[..., None]), -7, 7).astype(np.int32)
    q_u4 = (q + 8).astype(np.uint8)
    # Pack pairs along last dim (even width: 64 or 172!)
    packed = ((q_u4[..., 0::2] << 4) | q_u4[..., 1::2]).astype(np.uint8)
    sq = np.round(s * (1 << 20)).astype(np.int32) # Q20 row scale
    return packed, sq

rope_c = np.zeros((MAX_SEQ, hd // 2), np.int32)
rope_s = np.zeros((MAX_SEQ, hd // 2), np.int32)
for pos in range(MAX_SEQ):
    for j in range(hd // 2):
        freq = 1.0 / (10000.0 ** ((2 * j) / hd))
        rope_c[pos, j] = int(round(np.cos(pos * freq) * 32768))
        rope_s[pos, j] = int(round(np.sin(pos * freq) * 32768))

exp_lut = np.array([int(round(np.exp(-i / 32.0) * 65536)) for i in range(385)], np.int32)

out = bytearray()
out += struct.pack("<4s7i", b"L2Q4", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, MAX_SEQ)
out += to_q16(rms_att).tobytes()
out += to_q16(rms_ffn).tobytes()
out += to_q16(rms_final).tobytes()

for arr in (wq, wk, wv, wo, w1, w2, w3):
    pk, sq = qrow_q4(arr)
    out += pk.tobytes()
    out += sq.tobytes()

pk, sq = qrow_q4(tok_emb)
out += pk.tobytes()
out += sq.tobytes()

out += rope_c.tobytes()
out += rope_s.tobytes()
out += exp_lut.tobytes()

vbytes = bytearray()
voffs, vlens = [], []
for s in vocab:
    voffs.append(len(vbytes))
    vlens.append(len(s))
    vbytes += s
out += np.array(voffs, dtype=np.uint16).tobytes()
out += np.array(vlens, dtype=np.uint16).tobytes()
out += struct.pack("<I", len(vbytes))
out += vbytes

out_path = f"{BASE}/stories260K_int.bin"
open(out_path, "wb").write(out)
print(f"Wrote {out_path}: {len(out):,} bytes ({len(out)/1024:.1f} KB)")
