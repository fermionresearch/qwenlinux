#!/usr/bin/env python3
"""
qwen_hdl.py — Exact Neural-HDL Compiler targeting unmodified Qwen3_5DecoderLayer
(Qwen3_5RMSNorm + Qwen3_5GatedDeltaNet + Qwen3_5MLP).

All digital signals live in the widened CPU subspace [D_base : D_base + D_cpu]
with a dedicated constant ballast wire (BALLAST = 2048.0) and unit wire (ONE = 1.0).
Every Qwen3_5RMSNorm has weight = BALLAST / sqrt(D_total) - 1.0 on the CPU slice,
giving EXACT 1.0000 gain on every CPU wire with zero crosstalk to/from base Qwen dims.
"""
from __future__ import annotations

import math
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
)

BALLAST_VAL = 2048.0

# Exact differential (12, 4) encoding constants for Qwen3_5GatedDeltaNet (V=128)
_SILU_12 = 12.0 / (1.0 + math.exp(-12.0))
_SILU_4  = 4.0  / (1.0 + math.exp(-4.0))
# For 64 differential pairs filling all V=128 dims (2 words/row, ZERO padding):
_RMS_64PAIR = math.sqrt((_SILU_12**2 + _SILU_4**2) / 2.0)  # 8.926165...
_A64 = _SILU_12 / _RMS_64PAIR
_B64 = _SILU_4  / _RMS_64PAIR
DIFF64_WPOS = _A64 / (_A64**2 - _B64**2)   # maps (A,B)->1.0 and (B,A)->0.0!
DIFF64_WNEG = -_B64 / (_A64**2 - _B64**2)

# For 32 differential pairs + 64 padding dims at V_PAD = 8.036 -> exact same RMS!
V_PAD_32 = 8.036
_SILU_PAD = V_PAD_32 / (1.0 + math.exp(-V_PAD_32))
_RMS_32PAIR = math.sqrt((32.0 * (_SILU_12**2 + _SILU_4**2) + 64.0 * (_SILU_PAD**2)) / 128.0)
_A32 = _SILU_12 / _RMS_32PAIR
_B32 = _SILU_4  / _RMS_32PAIR
DIFF32_WPOS = _A32 / (_A32**2 - _B32**2)
DIFF32_WNEG = -_B32 / (_A32**2 - _B32**2)

# Gate scale for z = +16.0 -> silu(16.0)
_SILU_16 = 16.0 / (1.0 + math.exp(-16.0))


class WireSpace:
    """Named wire allocator in the widened CPU subspace [D_base, D_base + D_cpu)."""

    def __init__(self, d_base: int, d_cpu: int):
        self.d_base = d_base
        self.d_cpu = d_cpu
        self.d_total = d_base + d_cpu
        self.ptr = 0
        self.wires: dict[str, list[int]] = {}
        self.BALLAST = self.alloc("BALLAST", 1)[0]
        self.ONE = self.alloc("ONE", 1)[0]

    def alloc(self, name: str, width: int = 1) -> list[int]:
        assert name not in self.wires, f"Duplicate wire {name}"
        assert self.ptr + width <= self.d_cpu, f"Out of CPU wires: need {self.ptr + width} > {self.d_cpu}"
        idxs = [self.d_base + self.ptr + i for i in range(width)]
        self.ptr += width
        self.wires[name] = idxs
        return idxs

    def alloc1(self, name: str) -> int:
        return self.alloc(name, 1)[0]

    def __getitem__(self, name: str) -> list[int]:
        return self.wires[name]


def init_cpu_rmsnorm(norm: Qwen3_5RMSNorm, ws: WireSpace, dtype: torch.dtype):
    """Set Qwen3_5RMSNorm so CPU slice has exact 1.0000 gain when BALLAST=2048.0."""
    with torch.no_grad():
        gain = BALLAST_VAL / math.sqrt(ws.d_total)
        norm.weight.data[ws.d_base:].fill_(gain - 1.0)
        norm.weight.data = norm.weight.data.to(dtype)


def init_gdn_cpu_base(gdn: Qwen3_5GatedDeltaNet, dtype: torch.dtype):
    """Zero all weights of a CPU GDN layer and set decay=1.000000 (A_log=-20, dt_bias=-20) and norm.weight=1.0."""
    with torch.no_grad():
        for p in gdn.parameters():
            p.data.zero_()
        gdn.A_log.data.fill_(-20.0)
        gdn.dt_bias.data.fill_(-20.0)
        gdn.norm.weight.data.fill_(1.0)
        # Default conv1d tap 3 = 1.0 (identity pass-through of current token)
        gdn.conv1d.weight.data[:, 0, 3].fill_(1.0)


class GDNBuilder:
    """Exact compiler for a single unmodified Qwen3_5GatedDeltaNet module.

    Supports:
      - Static single-row 32-bit registers (dedicated vh at k=e_0)
      - conv1d(4) 3-token 32-bit word assemblers ({tap3[9:0], tap2[10:0], tap1[10:0]})
      - Dual-port 32-word Register Files (regs[0..31]) with write-before-read RAW forwarding
      - 1.0 MB/layer Pure-Binary 64-bit-pair RAM layers (128 heads x 1024 rows x 64 diff pairs)
      - Analog RC-oscillator counters (TICK_64, MD_32)
    """

    def __init__(self, gdn: Qwen3_5GatedDeltaNet, ws: WireSpace, dtype: torch.dtype = torch.bfloat16):
        self.gdn = gdn
        self.ws = ws
        self.dtype = dtype
        self.Hk = gdn.num_k_heads       # 16
        self.Hv = gdn.num_v_heads       # 128
        self.K = gdn.head_k_dim         # 1024
        self.V = gdn.head_v_dim         # 128
        self.D = ws.d_total
        self.ratio = self.Hv // self.Hk # 8
        init_gdn_cpu_base(gdn, dtype)
        # Work on CPU float32 views or directly on module tensors (in-place on CPU to save RAM!)
        self.qkv = gdn.in_proj_qkv.weight.data
        self.conv = gdn.conv1d.weight.data
        self.z = gdn.in_proj_z.weight.data
        self.b = gdn.in_proj_b.weight.data
        self.a = gdn.in_proj_a.weight.data
        self.out = gdn.out_proj.weight.data
        self.q_dim = self.Hk * self.K
        self.k_dim = self.Hk * self.K

    def _q_row(self, kh: int, idx: int) -> int:
        return kh * self.K + idx

    def _k_row(self, kh: int, idx: int) -> int:
        return self.q_dim + kh * self.K + idx

    def _v_row(self, vh: int, dim: int) -> int:
        return 2 * self.q_dim + vh * self.V + dim

    def _z_row(self, vh: int, dim: int) -> int:
        return vh * self.V + dim

    def _o_col(self, vh: int, dim: int) -> int:
        return vh * self.V + dim

    def set_static_qk(self, kh: int, row: int = 0):
        """Set key head `kh` to always select fixed row `row` (q = k = 16 * ONE at `row`)."""
        self.qkv[self._q_row(kh, row), self.ws.ONE] = 16.0
        self.qkv[self._k_row(kh, row), self.ws.ONE] = 16.0

    def set_b_cond(self, vh: int, cond_terms: list[tuple[int, float]], bias: float):
        """Set beta[vh] = sigmoid(sum(w*x) + bias)."""
        for col, w in cond_terms:
            self.b[vh, col] += w
        self.b[vh, self.ws.ONE] += bias

    def set_b_cmd_match(self, vh: int, tok_cmd: list[int], cmd_val: int, scale: float = 64.0):
        """Set beta[vh] = 1 iff 5-bit TOK_CMD == cmd_val (exact linear decode, inactive <= -32 -> 0 ULP decay in fp32!)."""
        pop = 0
        for bit in range(5):
            if (cmd_val >> bit) & 1:
                self.b[vh, tok_cmd[bit]] += scale
                pop += 1
            else:
                self.b[vh, tok_cmd[bit]] -= scale
        self.b[vh, self.ws.ONE] += scale * (-pop + 0.5)

    def set_z_always(self, vh: int, val: float = 16.0):
        """Enable output gate z[vh, 0..V-1] = val unconditionally."""
        r0 = self._z_row(vh, 0)
        self.z[r0 : r0 + self.V, self.ws.ONE] = val

    def set_z_wire(self, vh: int, cond_wire: int, val: float = 16.0):
        """Enable output gate z[vh, 0..V-1] = +val if cond_wire==1 else -val (exact mux!)."""
        r0 = self._z_row(vh, 0)
        self.z[r0 : r0 + self.V, cond_wire] += 2.0 * val
        self.z[r0 : r0 + self.V, self.ws.ONE] -= val

    def set_z_cond(self, vh: int, terms: list[tuple[int, float]], thresh: float, val: float = 16.0):
        """Enable output gate z[vh] = +val when sum(terms) > thresh else <= -val."""
        r0 = self._z_row(vh, 0)
        for col, w in terms:
            self.z[r0 : r0 + self.V, col] += 2.0 * val * w
        self.z[r0 : r0 + self.V, self.ws.ONE] += -2.0 * val * thresh

    def set_v_bits32(self, vh: int, bit_wires: list[int], pad: bool = True):
        """Encode up to 32 binary {0,1} wires into differential (12,4) pairs in v[0..63] (+ constant padding)."""
        assert len(bit_wires) <= 32
        for b, wcol in enumerate(bit_wires):
            r_p = self._v_row(vh, 2 * b)
            r_n = self._v_row(vh, 2 * b + 1)
            self.qkv[r_p, self.ws.ONE] = 4.0
            self.qkv[r_p, wcol] = 8.0
            self.qkv[r_n, self.ws.ONE] = 12.0
            self.qkv[r_n, wcol] = -8.0
        for b in range(len(bit_wires), 32):
            self.qkv[self._v_row(vh, 2 * b), self.ws.ONE] = 4.0
            self.qkv[self._v_row(vh, 2 * b + 1), self.ws.ONE] = 12.0
        if pad:
            r_pad = self._v_row(vh, 64)
            self.qkv[r_pad : r_pad + 64, self.ws.ONE] = V_PAD_32

    def set_v_conv_w32(self, vh: int, tok_data: list[int]):
        """Assemble 32-bit word from 3 consecutive 11-bit TOK_DATA tokens via native conv1d(4)!
          bits[0..10]  <- tap 1 (t-2)
          bits[11..21] <- tap 2 (t-1)
          bits[22..31] <- tap 3 (t)
        """
        for b in range(32):
            if b < 11:
                tap, d_idx = 1, b
            elif b < 22:
                tap, d_idx = 2, b - 11
            else:
                tap, d_idx = 3, b - 22
            r_p = self._v_row(vh, 2 * b)
            r_n = self._v_row(vh, 2 * b + 1)
            self.qkv[r_p, self.ws.ONE] = 4.0
            self.qkv[r_p, tok_data[d_idx]] = 8.0
            self.qkv[r_n, self.ws.ONE] = 12.0
            self.qkv[r_n, tok_data[d_idx]] = -8.0
            self.conv[r_p, 0, :] = 0.0
            self.conv[r_p, 0, tap] = 1.0
            self.conv[r_n, 0, :] = 0.0
            self.conv[r_n, 0, tap] = 1.0
        r_pad = self._v_row(vh, 64)
        self.qkv[r_pad : r_pad + 64, self.ws.ONE] = V_PAD_32

    def set_out_bits32(self, vh: int, out_wires: list[int], z_val: float = 16.0, bit_indices: list[int] | None = None):
        """Project differential (12,4) pairs from vh[0..63] into exact {0,1} out_wires (zero bias!)."""
        silu_z = z_val / (1.0 + math.exp(-z_val))
        wp = DIFF32_WPOS / silu_z
        wn = DIFF32_WNEG / silu_z
        idxs = bit_indices if bit_indices is not None else list(range(len(out_wires)))
        for b, wcol in zip(idxs, out_wires):
            self.out[wcol, self._o_col(vh, 2 * b)] += wp
            self.out[wcol, self._o_col(vh, 2 * b + 1)] += wn

    def set_reg32_keys(self, kh: int, q_bits5: list[int], k_bits5: list[int], k_en_wire: int | None = None):
        """Decode 5-bit register addresses into 32 1-hot rows [0..31] on key head `kh` (+16 match, <= -16 mismatch)."""
        for r in range(32):
            rq = self._q_row(kh, r)
            rk = self._k_row(kh, r)
            pop = 0
            for b in range(5):
                if (r >> b) & 1:
                    self.qkv[rq, q_bits5[b]] += 32.0
                    self.qkv[rk, k_bits5[b]] += 32.0
                    pop += 1
                else:
                    self.qkv[rq, q_bits5[b]] -= 32.0
                    self.qkv[rk, k_bits5[b]] -= 32.0
            self.qkv[rq, self.ws.ONE] += 32.0 * (-pop + 0.5)
            if k_en_wire is None:
                self.qkv[rk, self.ws.ONE] += 32.0 * (-pop + 0.5)
            else:
                self.qkv[rk, k_en_wire] += 32.0
                self.qkv[rk, self.ws.ONE] += 32.0 * (-pop - 0.5)

    def set_rc_counter(self, vh: int, beta_inv: float, pulse_wire: int, reset_wire: int, out_wire: int, pad_val: float = 256.0):
        """Compile an analog RC-oscillator counter inside value head `vh` (at k=e_0):
          - On pulse_wire=1, reset_wire=0: beta = 1/beta_inv, v[0] = beta_inv
          - On reset_wire=1:               beta = 1.0, v[0] = 0.0 (via reset_wire suppressing v[0]!)
          Wait: v[0] passes through silu! To keep v[0] cleanly >= 0 and exact:
            shift v[0] by +12.0? No: on reset we want S[0] = 0 -> v[0] = silu(-16) = 0.0!
            On pulse we want v[0] = beta_inv (32 or 64 -> silu(32)=32.000000, silu(64)=64.000000!)!
            And v[1..127] = pad_val (256.0 -> rms(o) = sqrt(127/128)*256.0 = 254.998, constant to 0.002%!).
        """
        # beta: idle -> -16; pulse -> logit(1/beta_inv); reset -> +16
        logit_p = math.log((1.0 / beta_inv) / (1.0 - 1.0 / beta_inv))
        self.b[vh, self.ws.ONE] = -16.0
        self.b[vh, pulse_wire] = logit_p - (-16.0)
        self.b[vh, reset_wire] = 16.0 - (-16.0) + 16.0  # dominates even if pulse==1 simultaneously!
        # v[0]: beta_inv when reset==0, -16.0 when reset==1 (silu(-16) = 0.0!)
        r0 = self._v_row(vh, 0)
        self.qkv[r0, self.ws.ONE] = beta_inv
        self.qkv[r0, reset_wire] = -(beta_inv + 16.0)
        # v[1..127] = pad_val constant
        self.qkv[r0 + 1 : r0 + self.V, self.ws.ONE] = pad_val
        self.set_z_always(vh, 16.0)
        # Project o_norm[0] back to exact scalar S[0] (in [0..beta_inv])!
        # o_norm[0] * silu(16) = (S[0] / rms_pad) * silu(16) -> multiply by rms_pad / silu(16)!
        rms_pad = math.sqrt(127.0 / 128.0) * pad_val
        self.out[out_wire, self._o_col(vh, 0)] = rms_pad / _SILU_16

    def compile_ram_layer_64bit(
        self,
        layer_en_wire: int,
        ram_re_wire: int,
        ram_we_wire: int,
        key_bits10: list[int],
        head_bits7: list[int],
        wr_even32: list[int],
        wr_odd32: list[int],
        out_even32: list[int],
        out_odd32: list[int],
    ):
        """Compile a 1.0 MB pure-binary 64-bit-pair GDN RAM layer (128 heads x 1024 rows x 64 diff pairs)!
        Vectorized construction (takes < 0.05s per layer!).
        """
        K, Hv, Hk, V = self.K, self.Hv, self.Hk, self.V
        assert K == 1024 and Hv == 128 and V == 128
        # 1. Decode 10-bit row address into 1024 1-hot keys across all 16 key heads (gated by layer_en!)
        rows = torch.arange(K, dtype=torch.int64)
        # bits_mat: [1024, 10] in {-1, +1}
        bits_mat = torch.stack([((rows >> b) & 1).float() * 2.0 - 1.0 for b in range(10)], dim=1)
        pops = ((rows.unsqueeze(1) >> torch.arange(10)) & 1).sum(dim=1).float()
        # Score = 16*(sum(bits_mat * key_bits) - pop + layer_en) -> +16 iff exact match AND layer_en==1, else <= 0 (-16 when layer_en==0)!
        # Wait: when layer_en==0 and exact match, sum - pop = 0 -> silu(0) = 0! When mismatch, <= -16 -> silu(-16) = 0!
        # Even safer: 16*(sum - pop + 2*layer_en - 1): match & en=1 -> +16; match & en=0 -> -16; mismatch & en=1 -> <= -16!
        q_block = torch.zeros((K, self.D), dtype=torch.float32)
        for b in range(10):
            q_block[:, key_bits10[b]] = 32.0 * bits_mat[:, b]
        q_block[:, layer_en_wire] = 32.0
        q_block[:, self.ws.ONE] = 32.0 * (-pops - 0.5)
        q_block_t = q_block.to(self.dtype)
        for kh in range(Hk):
            self.qkv[kh * K : (kh + 1) * K] = q_block_t
            self.qkv[self.q_dim + kh * K : self.q_dim + (kh + 1) * K] = q_block_t

        # 2. Value projection: 64 differential (12,4) pairs = wr_even[0..31] + wr_odd[0..31] (shared across all 128 heads!)
        v_block = torch.zeros((V, self.D), dtype=torch.float32)
        all_wr = wr_even32 + wr_odd32
        for b, wcol in enumerate(all_wr):
            v_block[2 * b, self.ws.ONE] = 4.0
            v_block[2 * b, wcol] = 8.0
            v_block[2 * b + 1, self.ws.ONE] = 12.0
            v_block[2 * b + 1, wcol] = -8.0
        v_block_t = v_block.to(self.dtype)
        for vh in range(Hv):
            r0 = self._v_row(vh, 0)
            self.qkv[r0 : r0 + V] = v_block_t

        # 3. Head decode for beta (write) and z (read): 7-bit head address [0..127]
        h_ids = torch.arange(Hv, dtype=torch.int64)
        h_mat = torch.stack([((h_ids >> b) & 1).float() * 2.0 - 1.0 for b in range(7)], dim=1)
        h_pops = ((h_ids.unsqueeze(1) >> torch.arange(7)) & 1).sum(dim=1).float()
        # Score for head match + enable (en in {0,1}) + layer_en (in {0,1}):
        #   beta (b_block): match & en=1 & layer_en=1 -> +32.0 (sigmoid = 1.0 exact);
        #                   any mismatch or disable -> <= -32.0 (sigmoid = 1.27e-14 -> 0 ULP change in fp32 forever!)
        #   z_head:         match & en=1 & layer_en=1 -> +16.0 (matches _SILU_16 readout scaling); else <= -16.0.
        b_block = torch.zeros((Hv, self.D), dtype=torch.float32)
        z_head = torch.zeros((Hv, self.D), dtype=torch.float32)
        for b in range(7):
            b_block[:, head_bits7[b]] = 64.0 * h_mat[:, b]
            z_head[:, head_bits7[b]] = 32.0 * h_mat[:, b]
        b_block[:, ram_we_wire] = 64.0
        b_block[:, layer_en_wire] = 64.0
        b_block[:, self.ws.ONE] = 64.0 * (-h_pops - 1.5)
        self.b.copy_(b_block.to(self.dtype))

        z_head[:, ram_re_wire] = 32.0
        z_head[:, layer_en_wire] = 32.0
        z_head[:, self.ws.ONE] = 32.0 * (-h_pops - 1.5)
        # Repeat each head's z-row across V=128 dims!
        self.z.view(Hv, V, self.D).copy_(z_head.unsqueeze(1).expand(Hv, V, self.D).to(self.dtype))

        # 4. Output projection: exact zero-bias {0, 1} decode for all 64 pairs across all 128 heads!
        wp = DIFF64_WPOS / _SILU_16
        wn = DIFF64_WNEG / _SILU_16
        out_block = torch.zeros((self.D, V), dtype=torch.float32)
        all_out = out_even32 + out_odd32
        for b, wcol in enumerate(all_out):
            out_block[wcol, 2 * b] = wp
            out_block[wcol, 2 * b + 1] = wn
        out_block_t = out_block.to(self.dtype)
        o_view = self.out.view(self.D, Hv, V)
        for vh in range(Hv):
            o_view[:, vh, :] = out_block_t


class MLPBuilder:
    """Exact SwiGLU gate compiler for a single unmodified Qwen3_5MLP layer.
    Uses exact power-of-2 bf16 gate constants and fast vectorized commit!"""

    def __init__(self, mlp: Qwen3_5MLP, ws: WireSpace, dtype: torch.dtype = torch.bfloat16):
        self.mlp = mlp
        self.ws = ws
        self.dtype = dtype
        self.d_total = ws.d_total
        self.max_neurons = mlp.intermediate_size
        self.dev = mlp.gate_proj.weight.device
        self._g_r: list[int] = []; self._g_c: list[int] = []; self._g_v: list[float] = []
        self._u_r: list[int] = []; self._u_c: list[int] = []; self._u_v: list[float] = []
        self._d_r: list[int] = []; self._d_c: list[int] = []; self._d_v: list[float] = []
        self.n = 0

    def _alloc(self, k: int = 1) -> int:
        assert self.n + k <= self.max_neurons, f"MLP overflow: {self.n + k} > {self.max_neurons}"
        idx = self.n
        self.n += k
        return idx

    def _add_g(self, r: int, c: int, v: float):
        self._g_r.append(r); self._g_c.append(c); self._g_v.append(v)

    def _add_u(self, r: int, c: int, v: float):
        self._u_r.append(r); self._u_c.append(c); self._u_v.append(v)

    def _add_d(self, r: int, c: int, v: float):
        self._d_r.append(r); self._d_c.append(c); self._d_v.append(v)

    def add_step(
        self,
        gate_terms: list[tuple[int, float]],
        thresh: float,
        out_terms: list[tuple[int, float]],
        up_terms: list[tuple[int, float]] | None = None,
        slope: float = 64.0,
        half_width: float = 0.25,
    ):
        """Add exact step(sum(w_i * x_i) > thresh) * up_val into out_terms using 2 SwiGLU neurons.
        Default slope=64, half_width=0.25 -> inv_norm = 1/32 = 0.03125 (100% EXACT in bfloat16!)."""
        i0 = self._alloc(2)
        i1 = i0 + 1
        for col, w in gate_terms:
            sw = slope * w
            self._add_g(i0, col, sw)
            self._add_g(i1, col, sw)
        self._add_g(i0, self.ws.ONE, slope * (-thresh + half_width))
        self._add_g(i1, self.ws.ONE, slope * (-thresh - half_width))

        if up_terms is None:
            self._add_u(i0, self.ws.ONE, 1.0)
            self._add_u(i1, self.ws.ONE, 1.0)
        else:
            for col, w in up_terms:
                self._add_u(i0, col, w)
                self._add_u(i1, col, w)

        inv_norm = 1.0 / (2.0 * slope * half_width)
        for col, w in out_terms:
            wi = w * inv_norm
            self._add_d(col, i0, wi)
            self._add_d(col, i1, -wi)

    def add_linear(
        self,
        in_terms: list[tuple[int, float]],
        out_terms: list[tuple[int, float]],
        cond_wire: int | None = None,
    ):
        """Add exact linear copy: out += sum(w * in) (optionally gated by cond_wire in {0, 1}).
        Uses gate=32.0, inv=1/32=0.03125 (100% EXACT power of 2 in bfloat16!)."""
        if cond_wire is None:
            i0 = self._alloc(1)
            self._add_g(i0, self.ws.ONE, 32.0)
            for col, w in in_terms:
                self._add_u(i0, col, w)
            for col, w in out_terms:
                self._add_d(col, i0, w / 32.0)
        else:
            self.add_step([(cond_wire, 1.0)], 0.5, out_terms, up_terms=in_terms)

    def add_and(self, pos_wires: list[int], neg_wires: list[int], out_terms: list[tuple[int, float]], up_terms: list[tuple[int, float]] | None = None):
        """Exact multi-input AND: (all pos_wires==1 AND all neg_wires==0) -> adds up_val into out_terms (2 neurons!)."""
        gt = [(w, 1.0) for w in pos_wires] + [(w, -1.0) for w in neg_wires]
        self.add_step(gt, len(pos_wires) - 0.5, out_terms, up_terms=up_terms)

    def add_or(self, wires: list[int], out_wire: int):
        """Exact multi-input OR: step(sum(wires) > 0.5) -> out_wire (2 neurons!)."""
        self.add_step([(w, 1.0) for w in wires], 0.5, [(out_wire, 1.0)])

    def add_eq_const(self, bit_wires: list[int], val: int, out_terms: list[tuple[int, float]], extra_pos: list[int] | None = None, extra_neg: list[int] | None = None, up_terms: list[tuple[int, float]] | None = None):
        """Exact equality check (bits == val) [& extra_pos & ~extra_neg] using ONLY 2 neurons!"""
        pos = list(extra_pos or [])
        neg = list(extra_neg or [])
        for b, w in enumerate(bit_wires):
            if (val >> b) & 1:
                pos.append(w)
            else:
                neg.append(w)
        self.add_and(pos, neg, out_terms, up_terms=up_terms)

    def add_copy_word(self, src_bits: list[int], dst_bits: list[int], cond_wire: int | None = None, regen: bool = False):
        """Copy N-bit word src -> dst (unconditionally or gated by cond_wire; regen=True gives rail-to-rail 0/1!)."""
        if regen:
            for s, d in zip(src_bits, dst_bits):
                if cond_wire is None:
                    self.add_and([s], [], [(d, 1.0)])
                else:
                    self.add_and([cond_wire, s], [], [(d, 1.0)])
        else:
            for s, d in zip(src_bits, dst_bits):
                self.add_linear([(s, 1.0)], [(d, 1.0)], cond_wire=cond_wire)

    def add_const_word(self, val: int, dst_bits: list[int], cond_wire: int | None = None):
        """Add constant integer val into dst_bits (only allocates neurons for 1-bits!)."""
        if cond_wire is None:
            for b, d in enumerate(dst_bits):
                if (val >> b) & 1:
                    self.add_linear([(self.ws.ONE, 1.0)], [(d, 1.0)])
        else:
            outs = [(d, 1.0) for b, d in enumerate(dst_bits) if (val >> b) & 1]
            if outs:
                self.add_step([(cond_wire, 1.0)], 0.5, outs)

    def add_mux_word(self, sel: int, a_bits: list[int], b_bits: list[int], out_bits: list[int]):
        """Exact 2:1 N-bit mux: out = sel ? b : a (3 neurons/bit!)."""
        for a, b, o in zip(a_bits, b_bits, out_bits):
            self.add_linear([(a, 1.0)], [(o, 1.0)])
            self.add_linear([(b, 1.0), (a, -1.0)], [(o, 1.0)], cond_wire=sel)

    def add_bitwise32(self, a_bits: list[int], b_bits: list[int], out_and: list[int], out_or: list[int], out_xor: list[int]):
        """Exact 32-bit AND, OR, XOR for {0, 1} bit wires in 1 MLP layer (128 neurons)."""
        for k in range(32):
            self.add_step([(a_bits[k], 1.0), (b_bits[k], 1.0)], 1.5, [(out_and[k], 1.0), (out_xor[k], -1.0)])
            self.add_step([(a_bits[k], 1.0), (b_bits[k], 1.0)], 0.5, [(out_or[k], 1.0), (out_xor[k], 1.0)])

    def add_byte_adc_lo4(self, rem_col: int, out_lo4_bits: list[int], slope: float = 32.0, scale: float = 1.0):
        """Stage 2 of 2-stage exact byte ADC for integer rem in [0, 15] (inv_norm = 1/16 = 0.0625 exact in bf16!)."""
        for k in range(1, 16):
            outs = []
            for b in range(4):
                prev_b = ((k - 1) >> b) & 1
                cur_b = (k >> b) & 1
                if cur_b != prev_b:
                    outs.append((out_lo4_bits[b], 1.0 if cur_b > prev_b else -1.0))
            self.add_step([(rem_col, 1.0 / scale)], float(k) - 0.5, outs, slope=slope, half_width=0.25)

    def commit(self):
        Wg = torch.zeros((self.max_neurons, self.d_total), dtype=torch.float32)
        Wu = torch.zeros((self.max_neurons, self.d_total), dtype=torch.float32)
        Wd = torch.zeros((self.d_total, self.max_neurons), dtype=torch.float32)
        if self._g_r:
            Wg.index_put_((torch.tensor(self._g_r), torch.tensor(self._g_c)), torch.tensor(self._g_v, dtype=torch.float32), accumulate=True)
        if self._u_r:
            Wu.index_put_((torch.tensor(self._u_r), torch.tensor(self._u_c)), torch.tensor(self._u_v, dtype=torch.float32), accumulate=True)
        if self._d_r:
            Wd.index_put_((torch.tensor(self._d_r), torch.tensor(self._d_c)), torch.tensor(self._d_v, dtype=torch.float32), accumulate=True)
        with torch.no_grad():
            self.mlp.gate_proj.weight.data.copy_(Wg.to(self.dev, dtype=self.dtype))
            self.mlp.up_proj.weight.data.copy_(Wu.to(self.dev, dtype=self.dtype))
            self.mlp.down_proj.weight.data.copy_(Wd.to(self.dev, dtype=self.dtype))


def compile_adder32_into_builders(
    builders: list[MLPBuilder],
    ws: WireSpace,
    a_bits: list[int],
    b_bits: list[int],
    is_sub: int,
    out_sum: list[int],
    out_cout: int,
    out_ltu: int,
    out_lts: int,
    out_eq: int,
    prefix: str,
):
    """Compile a 100% bfloat16-EXACT 32-bit Adder/Subtractor/Comparator into 5 MLPBuilders [b0..b4].
    Uses 8x 4-bit Nibbles (max integer = 30 << 128 bf16 exact limit!) + 2-level Carry-Lookahead.
    Timing:
      L0 (b0): raw nibble sums s_raw[0..7] in {0/16 .. 30/16} (exact in bf16!)
      L1 (b1): nibble G[0..7], P[0..7]
      L2 (b2): lo carries c[0..4], hi group G_hi/P_hi, conditional hi carries c5_0/1, c6_0/1, c7_0/1
      L3 (b3): exact c[5..7], COUT, LTU, EQ, and exact nibble vals n_val[0..7] in {0/16 .. 15/16}
      L4 (b4): 4-bit exact nibble ADC -> out_sum[0..31], plus out_lts!
    """
    b0, b1, b2, b3, b4 = builders
    s_raw = ws.alloc(f"{prefix}_s_raw", 8)
    g_n   = ws.alloc(f"{prefix}_g_n", 8)
    p_n   = ws.alloc(f"{prefix}_p_n", 8)
    c_n   = ws.alloc(f"{prefix}_c_n", 8)       # c_n[0..4] written in L2, c_n[5..7] written in L3
    g_hi  = ws.alloc1(f"{prefix}_g_hi")
    p_hi  = ws.alloc1(f"{prefix}_p_hi")
    c_h0  = ws.alloc(f"{prefix}_c_h0", 3)      # c[5..7] assuming c[4]==0
    c_h1  = ws.alloc(f"{prefix}_c_h1", 3)      # c[5..7] assuming c[4]==1
    n_val = ws.alloc(f"{prefix}_n_val", 8)

    # L0: exact 4-bit raw nibble sums scaled by 1/16 (values in {0/16..30/16}, 100% exact in bf16!)
    for j in range(8):
        at = [(a_bits[4*j + k], float(1 << k) / 16.0) for k in range(4)]
        bt = [(b_bits[4*j + k], float(1 << k) / 16.0) for k in range(4)]
        b0.add_linear(at + bt, [(s_raw[j], 1.0)])
        b0.add_linear([(ws.ONE, 15.0 / 16.0)] + [(c, -2.0 * w) for c, w in bt], [(s_raw[j], 1.0)], cond_wire=is_sub)

    # L1: nibble generate (16*s_raw >= 16) and propagate (16*s_raw == 15)
    for j in range(8):
        b1.add_step([(s_raw[j], 16.0)], 15.5, [(g_n[j], 1.0), (p_n[j], -1.0)])
        b1.add_step([(s_raw[j], 16.0)], 14.5, [(p_n[j], 1.0)])

    # L2: 4-nibble CLA for low half (c[0..4]) + high half group (G_hi, P_hi) + conditional carries (c_h0, c_h1)
    # Note: max linear gate weight = 16 -> max sum = 31 << 128 (100% exact in bf16!)
    b2.add_linear([(is_sub, 1.0)], [(c_n[0], 1.0)])
    b2.add_step([(g_n[0], 2.0), (p_n[0], 1.0), (is_sub, 1.0)], 1.5, [(c_n[1], 1.0)])
    b2.add_step([(g_n[1], 4.0), (p_n[1], 2.0), (g_n[0], 2.0), (p_n[0], 1.0), (is_sub, 1.0)], 3.5, [(c_n[2], 1.0)])
    b2.add_step([(g_n[2], 8.0), (p_n[2], 4.0), (g_n[1], 4.0), (p_n[1], 2.0), (g_n[0], 2.0), (p_n[0], 1.0), (is_sub, 1.0)], 7.5, [(c_n[3], 1.0)])
    b2.add_step([(g_n[3], 16.0), (p_n[3], 8.0), (g_n[2], 8.0), (p_n[2], 4.0), (g_n[1], 4.0), (p_n[1], 2.0), (g_n[0], 2.0), (p_n[0], 1.0), (is_sub, 1.0)], 15.5, [(c_n[4], 1.0)])

    # High half conditional carries (c4=0 vs c4=1) + group G_hi / P_hi
    b2.add_linear([(g_n[4], 1.0)], [(c_h0[0], 1.0)])
    b2.add_step([(g_n[4], 2.0), (p_n[4], 1.0)], 0.5, [(c_h1[0], 1.0)])
    b2.add_step([(g_n[5], 4.0), (p_n[5], 2.0), (g_n[4], 2.0)], 3.5, [(c_h0[1], 1.0)])
    b2.add_step([(g_n[5], 4.0), (p_n[5], 2.0), (g_n[4], 2.0), (p_n[4], 1.0)], 2.5, [(c_h1[1], 1.0)])
    b2.add_step([(g_n[6], 8.0), (p_n[6], 4.0), (g_n[5], 4.0), (p_n[5], 2.0), (g_n[4], 2.0)], 7.5, [(c_h0[2], 1.0)])
    b2.add_step([(g_n[6], 8.0), (p_n[6], 4.0), (g_n[5], 4.0), (p_n[5], 2.0), (g_n[4], 2.0), (p_n[4], 1.0)], 6.5, [(c_h1[2], 1.0)])
    b2.add_step([(g_n[7], 16.0), (p_n[7], 8.0), (g_n[6], 8.0), (p_n[6], 4.0), (g_n[5], 4.0), (p_n[5], 2.0), (g_n[4], 2.0)], 15.5, [(g_hi, 1.0)])
    b2.add_step([(p_n[4], 1.0), (p_n[5], 1.0), (p_n[6], 1.0), (p_n[7], 1.0)], 3.5, [(p_hi, 1.0)])

    # L3: Finalize carries c[5..7], COUT, LTU, EQ, and exact nibble sums n_val[0..7] = (16*s_raw + cin - 16*cout)/16!
    for idx in range(3):
        b3.add_and([c_h0[idx]], [c_n[4]], [(c_n[5 + idx], 1.0)])
        b3.add_and([c_h1[idx], c_n[4]], [], [(c_n[5 + idx], 1.0)])
    b3.add_step([(g_hi, 2.0), (p_hi, 1.0), (c_n[4], 1.0)], 1.5, [(out_cout, 1.0), (out_ltu, -1.0)])
    b3.add_linear([(ws.ONE, 1.0)], [(out_ltu, 1.0)])
    b3.add_step([(p_n[j], 1.0) for j in range(8)], 7.5, [(out_eq, 1.0)])

    # Exact nibble values (0..15 scaled by 1/16):
    #   j = 0..3: c_n[j] and c_n[j+1] are ALREADY ready in L3!
    #   j = 4..7: c_in and c_out are ready in L3 via conditional (c_n[4]==0 vs c_n[4]==1)!
    for j in range(4):
        b3.add_linear([(s_raw[j], 1.0), (c_n[j], 1.0 / 16.0), (c_n[j + 1], -1.0)], [(n_val[j], 1.0)])
    # j = 4..7: mux cin and cout directly on c_n[4] (2 neurons/nibble!)
    for j in range(4, 8):
        # When c_n[4]==0: cin = 0 (j==4) or c_h0[j-5], cout = c_h0[j-4] (j<7) or g_hi (j==7)
        # When c_n[4]==1: cin = 1 (j==4) or c_h1[j-5], cout = c_h1[j-4] (j<7) or (g_hi|p_hi) -> use step!
        in0 = [] if j == 4 else [(c_h0[j - 5], 1.0 / 16.0)]
        in1 = [(ws.ONE, 1.0 / 16.0)] if j == 4 else [(c_h1[j - 5], 1.0 / 16.0)]
        out0 = [(c_h0[j - 4], -1.0)] if j < 7 else [(g_hi, -1.0)]
        # For j==7 & c_n[4]==1: cout = g_hi | p_hi (note g_hi and p_hi are mutually exclusive since g_n[7]&p_n[7] are mutually exclusive?
        # Wait: if g_hi=1 and p_n[4..7]=1? Impossible! If p_hi=1 then ALL p_n[4..7]=1 so ALL g_n[4..7]=0 -> g_hi=0!
        # Therefore g_hi and p_hi are 100% MUTUALLY EXCLUSIVE, so g_hi | p_hi == g_hi + p_hi!!)
        out1 = [(c_h1[j - 4], -1.0)] if j < 7 else [(g_hi, -1.0), (p_hi, -1.0)]
        b3.add_and([], [c_n[4]], [(n_val[j], 1.0)], up_terms=[(s_raw[j], 1.0)] + in0 + out0)
        b3.add_and([c_n[4]], [], [(n_val[j], 1.0)], up_terms=[(s_raw[j], 1.0)] + in1 + out1)

    # L4: 4-bit exact nibble ADC for all 8 nibbles -> out_sum[0..31], plus exact out_lts!
    for j in range(8):
        b4.add_byte_adc_lo4(n_val[j], out_sum[4*j : 4*j + 4], slope=32.0, scale=1.0 / 16.0)
    b4.add_step([(a_bits[31], 1.0), (b_bits[31], -1.0), (out_ltu, 1.0)], 0.5, [(out_lts, 1.0)])


def compile_shifter32_into_builders(
    b0: MLPBuilder,
    b1: MLPBuilder,
    ws: WireSpace,
    a_bits: list[int],
    shamt_bits5: list[int],
    sh_mode: list[int],  # 00=SLL, 01=SRL, 10=SRA
    out_sh: list[int],
    prefix: str = "sh",
):
    """Compile exact 32-bit Barrel Shifter (SLL/SRL/SRA) into 2 MLPBuilders [b0, b1]."""
    sh_c = ws.alloc(f"{prefix}_c", 32)
    m0, m1 = sh_mode[0], sh_mode[1]
    s0, s1, s2, s3, s4 = shamt_bits5
    # Coarse shift (0/8/16/24)
    for c_amt in range(4):
        c0, c1 = c_amt & 1, (c_amt >> 1) & 1
        base_g = [(s3, 1.0 if c0 else -1.0), (s4, 1.0 if c1 else -1.0)]
        base_t = (c0 + c1) - 0.5
        shift = 8 * c_amt
        for k in range(32):
            if k - shift >= 0:
                b0.add_step(base_g + [(m0, -1.0), (m1, -1.0)], base_t, [(sh_c[k], 1.0)], up_terms=[(a_bits[k - shift], 1.0)])
            if k + shift < 32:
                b0.add_step(base_g + [(m0, 1.0), (m1, 1.0)], base_t + 1.0, [(sh_c[k], 1.0)], up_terms=[(a_bits[k + shift], 1.0)])
            else:
                b0.add_step(base_g + [(m1, 1.0)], base_t + 1.0, [(sh_c[k], 1.0)], up_terms=[(a_bits[31], 1.0)])
    # Fine shift (0..7)
    for f_amt in range(8):
        f0, f1, f2 = f_amt & 1, (f_amt >> 1) & 1, (f_amt >> 2) & 1
        base_g = [(s0, 1.0 if f0 else -1.0), (s1, 1.0 if f1 else -1.0), (s2, 1.0 if f2 else -1.0)]
        base_t = (f0 + f1 + f2) - 0.5
        for k in range(32):
            if k - f_amt >= 0:
                b1.add_step(base_g + [(m0, -1.0), (m1, -1.0)], base_t, [(out_sh[k], 1.0)], up_terms=[(sh_c[k - f_amt], 1.0)])
            if k + f_amt < 32:
                b1.add_step(base_g + [(m0, 1.0), (m1, 1.0)], base_t + 1.0, [(out_sh[k], 1.0)], up_terms=[(sh_c[k + f_amt], 1.0)])
            else:
                b1.add_step(base_g + [(m1, 1.0)], base_t + 1.0, [(out_sh[k], 1.0)], up_terms=[(a_bits[31], 1.0)])


def encode_ram_word64_to_gdn_state(even_u32: int, odd_u32: int) -> torch.Tensor:
    """Encode two 32-bit words into exact 128-dim differential (12,4) vector for GDN RAM state preload!"""
    v = torch.empty(128, dtype=torch.float32)
    for b in range(32):
        eb = (even_u32 >> b) & 1
        v[2 * b]     = _SILU_12 if eb else _SILU_4
        v[2 * b + 1] = _SILU_4  if eb else _SILU_12
        ob = (odd_u32 >> b) & 1
        v[64 + 2 * b]     = _SILU_12 if ob else _SILU_4
        v[64 + 2 * b + 1] = _SILU_4  if ob else _SILU_12
    return v


def encode_word32_to_gdn_state(val_u32: int) -> torch.Tensor:
    """Encode a 32-bit word into exact 128-dim differential (12,4) + pad vector for L0/L11/L12 state preload!"""
    v = torch.full((128,), _SILU_PAD, dtype=torch.float32)
    for b in range(32):
        bit = (val_u32 >> b) & 1
        v[2 * b]     = _SILU_12 if bit else _SILU_4
        v[2 * b + 1] = _SILU_4  if bit else _SILU_12
    return v
