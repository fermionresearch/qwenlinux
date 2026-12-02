#!/usr/bin/env python3
"""
rv32ima_spec.py — Complete, Bit-Exact Token-Bus Microarchitecture Reference for QwenLinux.

Every single state transition maps 1-to-1 to our compiled Qwen3_5ForCausalLM layers (L0..L21):
  - L0 (L_ctrl):      PC_HI/MID/LO, EA, SIB, WDATA (conv1d(4)), RAM addr/we mux
  - L1..L10 (L_ram):  10 MB unified word-addressable pure-binary GDN RAM (1.0 MB/layer, 2 words/row)
  - L11 (L_latch):    IR (on FETCH_LO), OLD_MEM & OLD_SIB (on EA_2), pre-decode MLP
  - L12 (L_reg_csr):  regs[0..31] (dual-port RAW), 16 sys/CSR regs, MD_HI/LO, uart_rx, RC-timer
  - L13..L21 (L_exec):RV32IMA decoder + 5-layer verified 32-bit ALU + token serializer -> lm_head
  - L22..L45 (L_base):24 unmodified stock Qwen/Qwen3.5-0.8B layers (identity pass-through on CPU wires)
"""
from __future__ import annotations

import struct
import time

CPU_VOCAB_BASE = 248320
RAM_BASE = 0x80000000
RAM_SIZE = 10 * 1024 * 1024  # 10 MB = 10 GDN layers * 1.0 MB/layer (2 words/row)

# 5-bit Token Bus Commands (CMD 0..31)
CMD_FETCH_LO   = 0
CMD_PC_MID     = 1
CMD_PC_HI      = 2
CMD_RD_0       = 3
CMD_RD_1       = 4
CMD_RD_2       = 5
CMD_EA_0       = 6
CMD_EA_1       = 7
CMD_EA_2       = 8
CMD_WD_0       = 9
CMD_WD_1       = 10
CMD_WD_2       = 11
CMD_CSR_0      = 12
CMD_CSR_1      = 13
CMD_CSR_2      = 14
CMD_MD_HI_0    = 15
CMD_MD_HI_1    = 16
CMD_MD_HI_2    = 17
CMD_MD_LO_0    = 18
CMD_MD_LO_1    = 19
CMD_MD_LO_2    = 20
CMD_SYS_0      = 21
CMD_SYS_1      = 22
CMD_SYS_2      = 23
CMD_SYS_SEL    = 24
CMD_UART_TX    = 25
CMD_UART_RX    = 26
CMD_UART_ACK   = 27
CMD_SIB_0      = 28  # conv1d w0 for L0.SIB (unmodified sibling word of 64-bit RAM pair)
CMD_SIB_1      = 29  # conv1d w1 for L0.SIB
CMD_SIB_2      = 30  # L0 commits SIB = {w2,w1,w0}
CMD_HALT       = 31

# L22 System State Register Indices
SYS_MSTATUS     = 0
SYS_MIE         = 1
SYS_MTVEC       = 2
SYS_MSCRATCH    = 3
SYS_MEPC        = 4
SYS_MCAUSE      = 5
SYS_MTVAL       = 6
SYS_MIP         = 7
SYS_CYCLEL      = 8
SYS_TIMERL      = 9
SYS_TIMERH      = 10
SYS_TIMERMATCHL = 11
SYS_TIMERMATCHH = 12
SYS_EXTRAFLAGS  = 13
SYS_MD_CTRL     = 14  # bits[5:0]=cnt (0..32), bit[6]=init_done, bit[7]=div_active
SYS_PHASE       = 15  # bits[4:0]=phase, bit[5]=trap_is_irq

CSR_TO_SYS = {
    0x300: SYS_MSTATUS,
    0x304: SYS_MIE,
    0x305: SYS_MTVEC,
    0x340: SYS_MSCRATCH,
    0x341: SYS_MEPC,
    0x342: SYS_MCAUSE,
    0x343: SYS_MTVAL,
    0x344: SYS_MIP,
    0xC00: SYS_CYCLEL,
}

PHASE_NONE      = 0
PHASE_TRAP_MEPC = 1
PHASE_TRAP_MCAU = 2
PHASE_TRAP_MTVL = 3
PHASE_TRAP_MSTA = 4
PHASE_TRAP_XFLG = 5
PHASE_TRAP_JUMP = 6
PHASE_MRET_EA   = 7
PHASE_MRET_XFLG = 8
PHASE_MRET_MSTA = 9
PHASE_MRET_JUMP = 10
PHASE_TICK_CYC  = 11
PHASE_TICK_TML  = 12
PHASE_TICK_TMH  = 13
PHASE_TICK_MIP  = 14
PHASE_LR_XFLG   = 15


def encode_tok(cmd: int, data11: int) -> int:
    return CPU_VOCAB_BASE + ((cmd & 0x1F) << 11) + (data11 & 0x7FF)


def decode_tok(tok: int) -> tuple[int, int]:
    v = tok - CPU_VOCAB_BASE
    return (v >> 11) & 0x1F, v & 0x7FF


def s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def u32(x: int) -> int:
    return x & 0xFFFFFFFF


class QwenLinuxRef:
    """Bit-exact token-level specification of the 22-layer compiled CPU inside 46-layer QwenLinux."""

    def __init__(self, ram_bytes: bytearray, timer_period: int = 32):
        assert len(ram_bytes) == RAM_SIZE
        self.ram = ram_bytes
        self.timer_period = timer_period

        # L0 state
        self.pc_hi = 0x80
        self.pc_mid = 0
        self.pc_lo = 0
        self.ea = 0
        self.sib = 0
        self.conv_buf = [0, 0, 0, 0]

        # L11 state
        self.ir = 0
        self.old_mem = 0
        self.old_sib = 0

        # L22 state
        self.regs = [0] * 32
        self.sys = [0] * 16
        self.sys[SYS_EXTRAFLAGS] = 3  # Machine mode
        self.sys_idx = 0
        self.md_hi = 0
        self.md_lo = 0
        self.uart_rx = 0xFFFFFFFF
        self.tick_cnt = 0

        # Telemetry
        self.total_tokens = 0
        self.total_insns = 0
        self.tx_chars: list[int] = []
        self.halted = False

    @property
    def pc(self) -> int:
        return ((self.pc_hi & 0xFF) << 24) | ((self.pc_mid & 0x7FF) << 13) | ((self.pc_lo & 0x7FF) << 2)

    def _ram_read_word(self, addr: int) -> int:
        ofs = (addr - RAM_BASE) & ~3
        if 0 <= ofs <= RAM_SIZE - 4:
            return struct.unpack_from("<I", self.ram, ofs)[0]
        return 0

    def _ram_write_word(self, addr: int, val: int):
        ofs = (addr - RAM_BASE) & ~3
        if 0 <= ofs <= RAM_SIZE - 4:
            struct.pack_into("<I", self.ram, ofs, val & 0xFFFFFFFF)

    def _emit_pc_advance(self, next_pc: int) -> int:
        n_hi = (next_pc >> 24) & 0xFF
        n_mid = (next_pc >> 13) & 0x7FF
        n_lo = (next_pc >> 2) & 0x7FF
        if n_hi != self.pc_hi:
            return encode_tok(CMD_PC_HI, n_hi)
        if n_mid != self.pc_mid:
            return encode_tok(CMD_PC_MID, n_mid)
        return encode_tok(CMD_FETCH_LO, n_lo)

    def _decode_ir(self, ir: int):
        op = ir & 0x7F
        rd = (ir >> 7) & 0x1F
        f3 = (ir >> 12) & 0x7
        rs1_i = (ir >> 15) & 0x1F
        rs2_i = (ir >> 20) & 0x1F
        f7 = (ir >> 25) & 0x7F
        imm_i = s32((ir >> 20) | (0xFFFFF000 if (ir & 0x80000000) else 0))
        imm_s = s32(((ir >> 7) & 0x1F) | ((ir & 0xFE000000) >> 20) | (0xFFFFF000 if (ir & 0x80000000) else 0))
        imm_b = s32(((ir & 0xF00) >> 7) | ((ir & 0x7E000000) >> 20) | ((ir & 0x80) << 4) | ((ir >> 31) << 12) | (0xFFFFE000 if (ir & 0x80000000) else 0))
        imm_u = ir & 0xFFFFF000
        imm_j = s32(((ir & 0x80000000) >> 11) | ((ir & 0x7FE00000) >> 20) | ((ir & 0x00100000) >> 9) | (ir & 0x000FF000) | (0xFFE00000 if (ir & 0x80000000) else 0))
        csrno = (ir >> 20) & 0xFFF
        return op, rd, f3, rs1_i, rs2_i, f7, imm_i, imm_s, imm_b, imm_u, imm_j, csrno

    def _read_csr(self, csrno: int) -> int:
        if csrno in CSR_TO_SYS:
            return self.sys[CSR_TO_SYS[csrno]]
        if csrno == 0xF11:
            return 0xFF0FF0FF
        if csrno == 0x301:
            return 0x40401101
        if csrno == 0x140:
            return self.uart_rx
        return 0

    def _compute_ld_val(self, f3: int, ea: int, old_mem: int) -> int:
        byte_ofs = ea & 3
        if f3 == 2: return old_mem
        if f3 == 0:
            b = (old_mem >> (8 * byte_ofs)) & 0xFF
            return u32(b | 0xFFFFFF00) if (b & 0x80) else b
        if f3 == 4:
            return (old_mem >> (8 * byte_ofs)) & 0xFF
        if f3 == 1:
            h = (old_mem >> (8 * (byte_ofs & 2))) & 0xFFFF
            return u32(h | 0xFFFF0000) if (h & 0x8000) else h
        if f3 == 5:
            return (old_mem >> (8 * (byte_ofs & 2))) & 0xFFFF
        return 0

    def _compute_st_word(self, f3: int, ea: int, old_mem: int, rs2: int) -> int:
        byte_ofs = ea & 3
        if f3 == 2: return rs2
        if f3 == 0:
            sh = 8 * byte_ofs
            return (old_mem & ~(0xFF << sh)) | ((rs2 & 0xFF) << sh)
        if f3 == 1:
            sh = 8 * (byte_ofs & 2)
            return (old_mem & ~(0xFFFF << sh)) | ((rs2 & 0xFFFF) << sh)
        return rs2

    def _compute_amo_write(self, f7: int, old_mem: int, rs2: int) -> int:
        irmid = (f7 >> 2) & 0x1F
        if irmid == 1: return rs2
        if irmid == 0: return u32(rs2 + old_mem)
        if irmid == 4: return rs2 ^ old_mem
        if irmid == 12: return rs2 & old_mem
        if irmid == 8: return rs2 | old_mem
        if irmid == 16: return rs2 if s32(rs2) < s32(old_mem) else old_mem
        if irmid == 20: return rs2 if s32(rs2) > s32(old_mem) else old_mem
        if irmid == 24: return rs2 if rs2 < old_mem else old_mem
        if irmid == 28: return rs2 if rs2 > old_mem else old_mem
        return rs2

    def _compute_alu_and_nextpc(self) -> tuple[int, int, bool, int]:
        ir = self.ir
        pc = self.pc
        op, rd, f3, rs1_i, rs2_i, f7, imm_i, imm_s, imm_b, imm_u, imm_j, csrno = self._decode_ir(ir)
        rs1 = self.regs[rs1_i]
        rs2 = self.regs[rs2_i]
        next_pc = u32(pc + 4)

        if op == 0x37: return imm_u, next_pc, (rd != 0), 0
        if op == 0x17: return u32(pc + imm_u), next_pc, (rd != 0), 0
        if op == 0x6F: return next_pc, u32(pc + imm_j), (rd != 0), 0
        if op == 0x67: return next_pc, u32((rs1 + imm_i) & ~1), (rd != 0), 0
        if op == 0x63:
            if f3 == 0: taken = (rs1 == rs2)
            elif f3 == 1: taken = (rs1 != rs2)
            elif f3 == 4: taken = (s32(rs1) < s32(rs2))
            elif f3 == 5: taken = (s32(rs1) >= s32(rs2))
            elif f3 == 6: taken = (rs1 < rs2)
            elif f3 == 7: taken = (rs1 >= rs2)
            else: return 0, next_pc, False, 3
            return 0, (u32(pc + imm_b) if taken else next_pc), False, 0
        if op in (0x13, 0x33):
            is_reg = (op == 0x33)
            b = rs2 if is_reg else u32(imm_i)
            if f3 == 0: res = u32(rs1 - b) if (is_reg and (f7 & 0x20)) else u32(rs1 + b)
            elif f3 == 1: res = u32(rs1 << (b & 31))
            elif f3 == 2: res = 1 if s32(rs1) < s32(b) else 0
            elif f3 == 3: res = 1 if rs1 < b else 0
            elif f3 == 4: res = rs1 ^ b
            elif f3 == 5: res = u32(s32(rs1) >> (b & 31)) if (f7 & 0x20) else (rs1 >> (b & 31))
            elif f3 == 6: res = rs1 | b
            elif f3 == 7: res = rs1 & b
            return res, next_pc, (rd != 0), 0
        return 0, next_pc, False, 0

    def _muldiv_step(self, cmd: int, f3: int, rs1: int, rs2: int, rd: int, next_pc_seq: int) -> int:
        """Exact 32-step shift-and-add (MUL*) / restoring-division (DIV*/REM*) micro-loop
        using ONLY 32-bit addition/subtraction and bit-shifts!"""
        def emit_w(c0, c1, c2, val, extra_b10=0):
            if cmd == c0: return encode_tok(c1, (val >> 11) & 0x7FF)
            if cmd == c1: return encode_tok(c2, ((val >> 22) & 0x3FF) | (extra_b10 << 10))
            return encode_tok(c0, val & 0x7FF)

        is_div = (f3 >= 4)
        signed_a = (f3 in (1, 2, 4, 6))
        signed_b = (f3 in (1, 4, 6))
        a_neg = signed_a and bool(rs1 & 0x80000000)
        b_neg = signed_b and bool(rs2 & 0x80000000)
        a_abs = u32(-s32(rs1)) if a_neg else rs1
        b_abs = u32(-s32(rs2)) if b_neg else rs2

        # Special division corner cases (zero divisor, INT32_MIN / -1)
        if is_div:
            if rs2 == 0:
                res = 0xFFFFFFFF if (f3 in (4, 5)) else rs1
                if cmd != CMD_RD_2 and rd != 0:
                    return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, res)
                return self._emit_pc_advance(next_pc_seq)
            if f3 in (4, 6) and rs1 == 0x80000000 and rs2 == 0xFFFFFFFF:
                res = 0x80000000 if f3 == 4 else 0
                if cmd != CMD_RD_2 and rd != 0:
                    return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, res)
                return self._emit_pc_advance(next_pc_seq)

        md_ctrl = self.sys[SYS_MD_CTRL]
        init_done = (md_ctrl >> 6) & 1
        cnt = md_ctrl & 0x3F

        # Step 0: Latch EA = b_abs, then MD_HI = 0, MD_LO = a_abs, cnt = 0, init_done = 1
        if not init_done:
            if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, b_abs)
            if cmd in (CMD_EA_2, CMD_MD_HI_0, CMD_MD_HI_1):
                return emit_w(CMD_MD_HI_0, CMD_MD_HI_1, CMD_MD_HI_2, 0)
            if cmd in (CMD_MD_HI_2, CMD_MD_LO_0, CMD_MD_LO_1):
                return emit_w(CMD_MD_LO_0, CMD_MD_LO_1, CMD_MD_LO_2, a_abs, extra_b10=1)

        # Steps 1..32: Execute one bit of shift-and-add or restoring division using b_abs = self.ea!
        b_op = self.ea
        if cnt < 32:
            if not is_div:
                s_full = self.md_hi + (b_op if (self.md_lo & 1) else 0)
                new_hi = (s_full >> 1) & 0xFFFFFFFF
                bit_out = s_full & 1
                md_bit = (md_ctrl >> 7) & 1
                new_lo = ((md_bit << 31) | (self.md_lo >> 1)) & 0xFFFFFFFF
            else:
                carry_hi = (self.md_hi >> 31) & 1
                r_sh = ((self.md_hi << 1) | (self.md_lo >> 31)) & 0xFFFFFFFF
                sub_ok = 1 if (carry_hi or (r_sh >= b_op)) else 0
                new_hi = u32(r_sh - b_op) if sub_ok else r_sh
                bit_out = sub_ok
                md_bit = (md_ctrl >> 7) & 1
                new_lo = ((self.md_lo << 1) | md_bit) & 0xFFFFFFFF

            if cmd in (CMD_MD_LO_2, CMD_MD_HI_0, CMD_MD_HI_1):
                return emit_w(CMD_MD_HI_0, CMD_MD_HI_1, CMD_MD_HI_2, new_hi, extra_b10=bit_out)
            if cmd in (CMD_MD_HI_2, CMD_MD_LO_0, CMD_MD_LO_1):
                return emit_w(CMD_MD_LO_0, CMD_MD_LO_1, CMD_MD_LO_2, new_lo, extra_b10=0)

        # Done (cnt == 32): apply sign correction and write rd!
        if not is_div:
            neg = a_neg ^ b_neg
            if neg:
                # 64-bit two's complement negate of (md_hi, md_lo)
                lo_n = u32(-s32(self.md_lo))
                hi_n = u32((~self.md_hi) + (1 if self.md_lo == 0 else 0))
            else:
                lo_n, hi_n = self.md_lo, self.md_hi
            res = lo_n if f3 == 0 else hi_n
        else:
            if f3 in (4, 5):  # DIV / DIVU
                neg = a_neg ^ b_neg
                res = u32(-s32(self.md_lo)) if neg else self.md_lo
            else:  # REM / REMU
                res = u32(-s32(self.md_hi)) if a_neg else self.md_hi

        if cmd != CMD_RD_2 and rd != 0:
            return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, res)
        return self._emit_pc_advance(next_pc_seq)

    def step_token(self, tok: int) -> int:
        cmd, d11 = decode_tok(tok)
        self.total_tokens += 1

        self.conv_buf = self.conv_buf[1:] + [d11]
        w32 = (self.conv_buf[1] & 0x7FF) | ((self.conv_buf[2] & 0x7FF) << 11) | ((self.conv_buf[3] & 0x3FF) << 22)

        # ==================== L0 (L_ctrl) ====================
        ram_addr = 0
        ram_we = False
        ram_wdata = 0
        if cmd == CMD_FETCH_LO:
            self.pc_lo = d11
            ram_addr = self.pc
            self.total_insns += 1
        elif cmd == CMD_PC_MID:
            self.pc_mid = d11
        elif cmd == CMD_PC_HI:
            self.pc_hi = d11 & 0xFF
        elif cmd == CMD_EA_2:
            self.ea = w32
            ram_addr = self.ea
        elif cmd == CMD_SIB_2:
            self.sib = w32
        elif cmd == CMD_WD_2:
            ram_addr = self.ea
            ram_wdata = w32
            if RAM_BASE <= self.ea <= RAM_BASE + RAM_SIZE - 4:
                ram_we = True

        # ==================== L1..L10 (L_ram: 64-bit aligned pairs!) ====================
        ram_even, ram_odd = 0, 0
        if ram_we:
            pair_base = ram_addr & ~7
            if ram_addr & 4:
                self._ram_write_word(pair_base, self.sib)
                self._ram_write_word(pair_base + 4, ram_wdata)
            else:
                self._ram_write_word(pair_base, ram_wdata)
                self._ram_write_word(pair_base + 4, self.sib)
        elif cmd in (CMD_FETCH_LO, CMD_EA_2):
            pair_base = ram_addr & ~7
            ram_even = self._ram_read_word(pair_base)
            ram_odd = self._ram_read_word(pair_base + 4)

        # ==================== L11 (L_latch) ====================
        if cmd == CMD_FETCH_LO:
            self.ir = ram_odd if (self.pc & 4) else ram_even
        elif cmd == CMD_EA_2:
            self.old_mem = ram_odd if (self.ea & 4) else ram_even
            self.old_sib = ram_even if (self.ea & 4) else ram_odd

        # ==================== L22 (L_reg_csr) ====================
        ir = self.ir
        op, rd, f3, rs1_i, rs2_i, f7, imm_i, imm_s, imm_b, imm_u, imm_j, csrno = self._decode_ir(ir)

        if cmd == CMD_FETCH_LO:
            self.tick_cnt += 1
            self.sys[SYS_PHASE] = 0
            self.sys[SYS_MD_CTRL] = 0
        elif cmd == CMD_RD_2:
            if rd != 0:
                self.regs[rd] = w32
        elif cmd == CMD_WD_2:
            if self.ea == 0x11004000:
                self.sys[SYS_TIMERMATCHL] = w32
            elif self.ea == 0x11004004:
                self.sys[SYS_TIMERMATCHH] = w32
            elif self.ea == 0x11100000 and w32 == 0x5555:
                self.halted = True
                return encode_tok(CMD_HALT, 0)
        elif cmd == CMD_CSR_2:
            if csrno in CSR_TO_SYS and csrno != 0xC00:
                self.sys[CSR_TO_SYS[csrno]] = w32
        elif cmd == CMD_MD_HI_2:
            self.md_hi = w32
            self.sys[SYS_MD_CTRL] = (self.sys[SYS_MD_CTRL] & ~0x80) | (((d11 >> 10) & 1) << 7)
        elif cmd == CMD_MD_LO_2:
            self.md_lo = w32
            if d11 & 0x400:
                self.sys[SYS_MD_CTRL] = 0x40  # init_done=1, cnt=0
            else:
                cnt = (self.sys[SYS_MD_CTRL] & 0x3F) + 1
                self.sys[SYS_MD_CTRL] = 0x40 | cnt
        elif cmd == CMD_SYS_SEL:
            self.sys_idx = d11 & 0xF
            new_phase = (d11 >> 4) & 0x1F
            is_irq = (d11 >> 9) & 1
            self.sys[SYS_PHASE] = new_phase | (is_irq << 5)
            if d11 & 0x400:
                self.tick_cnt = 0
        elif cmd == CMD_SYS_2:
            self.sys[self.sys_idx] = w32
        elif cmd == CMD_UART_TX:
            self.tx_chars.append(d11 & 0xFF)
        elif cmd == CMD_UART_RX:
            self.uart_rx = (d11 & 0xFF) if (d11 & 0x100) else 0xFFFFFFFF
            return encode_tok(CMD_FETCH_LO, self.pc_lo)
        elif cmd == CMD_UART_ACK:
            self.uart_rx = 0xFFFFFFFF

        # ==================== L23..L28 (L_exec) ====================
        phase = self.sys[SYS_PHASE] & 0x1F
        trap_is_irq = (self.sys[SYS_PHASE] >> 5) & 1
        rs1 = self.regs[rs1_i]
        rs2 = self.regs[rs2_i]
        pc = self.pc
        next_pc_seq = u32(pc + 4)

        def emit_w(c0, c1, c2, val, extra_b10=0):
            if cmd == c0: return encode_tok(c1, (val >> 11) & 0x7FF)
            if cmd == c1: return encode_tok(c2, ((val >> 22) & 0x3FF) | (extra_b10 << 10))
            return encode_tok(c0, val & 0x7FF)

        # --- Multi-step PC updates ---
        if cmd == CMD_PC_HI:
            return encode_tok(CMD_PC_MID, (self._target_pc(phase) >> 13) & 0x7FF)
        if cmd == CMD_PC_MID:
            return encode_tok(CMD_FETCH_LO, (self._target_pc(phase) >> 2) & 0x7FF)

        # --- Timer Tick Phase ---
        if phase == PHASE_TICK_CYC:
            val = u32(self.sys[SYS_CYCLEL] + self.timer_period)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_TIMERL | (PHASE_TICK_TML << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, val)
        if phase == PHASE_TICK_TML:
            new_tl = u32(self.sys[SYS_TIMERL] + 1)
            if cmd == CMD_SYS_2:
                if self.sys[SYS_TIMERL] == 0:
                    return encode_tok(CMD_SYS_SEL, SYS_TIMERH | (PHASE_TICK_TMH << 4))
                return encode_tok(CMD_SYS_SEL, SYS_MIP | (PHASE_TICK_MIP << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_tl)
        if phase == PHASE_TICK_TMH:
            val = u32(self.sys[SYS_TIMERH] + 1)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_MIP | (PHASE_TICK_MIP << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, val)
        if phase == PHASE_TICK_MIP:
            th, tl = self.sys[SYS_TIMERH], self.sys[SYS_TIMERL]
            mh, ml = self.sys[SYS_TIMERMATCHH], self.sys[SYS_TIMERMATCHL]
            fire = ((th > mh) or (th == mh and tl > ml)) and ((mh != 0) or (ml != 0))
            new_mip = (self.sys[SYS_MIP] | (1 << 7)) if fire else (self.sys[SYS_MIP] & ~(1 << 7))
            if cmd == CMD_SYS_2:
                if (new_mip & (1 << 7)) and (self.sys[SYS_MIE] & (1 << 7)) and (self.sys[SYS_MSTATUS] & 8):
                    return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4) | (1 << 9))
                return encode_tok(CMD_SYS_SEL, 0)  # phase=NONE, resume current IR!
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_mip)

        # --- Trap Phase (mepc -> mcause -> mtval -> mstatus -> extraflags -> jump mtvec) ---
        if phase == PHASE_TRAP_MEPC:
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_MCAUSE | (PHASE_TRAP_MCAU << 4) | (trap_is_irq << 9))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, pc)
        if phase == PHASE_TRAP_MCAU:
            mcause = self._trap_mcause(trap_is_irq)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_MTVAL | (PHASE_TRAP_MTVL << 4) | (trap_is_irq << 9))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, mcause)
        if phase == PHASE_TRAP_MTVL:
            mtval = self._trap_mtval(trap_is_irq)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_MSTATUS | (PHASE_TRAP_MSTA << 4) | (trap_is_irq << 9))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, mtval)
        if phase == PHASE_TRAP_MSTA:
            mst = self.sys[SYS_MSTATUS]
            xfl = self.sys[SYS_EXTRAFLAGS]
            new_mst = ((mst & 0x08) << 4) | ((xfl & 3) << 11)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_EXTRAFLAGS | (PHASE_TRAP_XFLG << 4) | (trap_is_irq << 9))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_mst)
        if phase == PHASE_TRAP_XFLG:
            new_xfl = self.sys[SYS_EXTRAFLAGS] | 3
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_PHASE | (PHASE_TRAP_JUMP << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_xfl)
        if phase == PHASE_TRAP_JUMP:
            return self._emit_pc_advance(self.sys[SYS_MTVEC])

        # --- MRET Phase (save new_mstatus in EA -> update extraflags -> update mstatus=EA -> jump mepc) ---
        if phase == PHASE_MRET_EA:
            mst = self.sys[SYS_MSTATUS]
            xfl = self.sys[SYS_EXTRAFLAGS]
            new_mst = ((mst & 0x80) >> 4) | ((xfl & 3) << 11) | 0x80
            if cmd == CMD_EA_2:
                return encode_tok(CMD_SYS_SEL, SYS_EXTRAFLAGS | (PHASE_MRET_XFLG << 4))
            return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, new_mst)
        if phase == PHASE_MRET_XFLG:
            mst = self.sys[SYS_MSTATUS]
            xfl = self.sys[SYS_EXTRAFLAGS]
            new_xfl = (xfl & ~3) | ((mst >> 11) & 3)
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_MSTATUS | (PHASE_MRET_MSTA << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_xfl)
        if phase == PHASE_MRET_MSTA:
            if cmd == CMD_SYS_2:
                return encode_tok(CMD_SYS_SEL, SYS_PHASE | (PHASE_MRET_JUMP << 4))
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, self.ea)
        if phase == PHASE_MRET_JUMP:
            return self._emit_pc_advance(self.sys[SYS_MEPC])

        # --- LR.W extraflags update phase ---
        if phase == PHASE_LR_XFLG:
            ofs = u32(self.ea - RAM_BASE)
            new_xfl = (self.sys[SYS_EXTRAFLAGS] & 7) | u32(ofs << 3)
            if cmd == CMD_SYS_2:
                return self._emit_pc_advance(next_pc_seq)
            return emit_w(CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, new_xfl)

        # --- RC-Oscillator Timer Tick Check (on CMD_FETCH_LO!) ---
        if cmd == CMD_FETCH_LO and self.tick_cnt >= self.timer_period:
            return encode_tok(CMD_SYS_SEL, SYS_CYCLEL | (PHASE_TICK_CYC << 4) | 0x400)

        # --- RV32M (MUL/DIV/REM) ---
        if op == 0x33 and f7 == 1:
            return self._muldiv_step(cmd, f3, rs1, rs2, rd, next_pc_seq)

        # --- Fast-path RV32I ALU / LUI / AUIPC / JAL / BRANCH / FENCE ---
        if op in (0x37, 0x17, 0x6F, 0x63, 0x0F, 0x13, 0x33):
            rval, npc, needs_rd, trap = self._compute_alu_and_nextpc()
            if trap:
                return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
            if needs_rd and cmd != CMD_RD_2:
                return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, rval)
            return self._emit_pc_advance(npc)

        # --- JALR ---
        if op == 0x67:
            target = u32((rs1 + imm_i) & ~1)
            if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, target)
            if cmd in (CMD_EA_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, next_pc_seq)
            return self._emit_pc_advance(self.ea)

        # --- LOAD ---
        if op == 0x03:
            ea = u32(rs1 + imm_i)
            if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, ea)
            if self.ea == 0x1100BFF8: ld_val = self.sys[SYS_TIMERL]
            elif self.ea == 0x1100BFFC: ld_val = self.sys[SYS_TIMERH]
            elif self.ea == 0x10000005: ld_val = 0x60
            elif RAM_BASE <= self.ea <= RAM_BASE + RAM_SIZE - 4:
                ld_val = self._compute_ld_val(f3, self.ea, self.old_mem)
            elif 0x10000000 <= self.ea < 0x12000000:
                ld_val = 0
            else:
                return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
            if cmd in (CMD_EA_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, ld_val)
            return self._emit_pc_advance(next_pc_seq)

        # --- STORE ---
        if op == 0x23:
            ea = u32(rs1 + imm_s)
            if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, ea)
            in_ram = (RAM_BASE <= self.ea <= RAM_BASE + RAM_SIZE - 4)
            in_mmio = (0x10000000 <= self.ea < 0x12000000)
            if not (in_ram or in_mmio):
                return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
            if in_ram and cmd in (CMD_EA_2, CMD_SIB_0, CMD_SIB_1):
                return emit_w(CMD_SIB_0, CMD_SIB_1, CMD_SIB_2, self.old_sib)
            if cmd in (CMD_SIB_2, CMD_EA_2, CMD_WD_0, CMD_WD_1):
                wval = self._compute_st_word(f3, self.ea, self.old_mem, rs2) if in_ram else rs2
                return emit_w(CMD_WD_0, CMD_WD_1, CMD_WD_2, wval)
            return self._emit_pc_advance(next_pc_seq)

        # --- RV32A (LR.W / SC.W / AMO*.W) ---
        if op == 0x2F:
            irmid = (f7 >> 2) & 0x1F
            if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, rs1)
            ofs = u32(self.ea - RAM_BASE)
            if ofs >= RAM_SIZE - 3:
                return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
            if irmid == 2:  # LR.W
                if cmd in (CMD_EA_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                    return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, self.old_mem)
                return encode_tok(CMD_SYS_SEL, SYS_EXTRAFLAGS | (PHASE_LR_XFLG << 4))
            if irmid == 3:  # SC.W
                fail = 1 if ((self.sys[SYS_EXTRAFLAGS] >> 3) != (ofs & 0x1FFFFFFF)) else 0
                if fail == 0 and cmd in (CMD_EA_2, CMD_SIB_0, CMD_SIB_1):
                    return emit_w(CMD_SIB_0, CMD_SIB_1, CMD_SIB_2, self.old_sib)
                if fail == 0 and cmd in (CMD_SIB_2, CMD_WD_0, CMD_WD_1):
                    return emit_w(CMD_WD_0, CMD_WD_1, CMD_WD_2, rs2)
                if cmd in (CMD_EA_2, CMD_WD_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                    return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, fail)
                return self._emit_pc_advance(next_pc_seq)
            if cmd in (CMD_EA_2, CMD_SIB_0, CMD_SIB_1):
                return emit_w(CMD_SIB_0, CMD_SIB_1, CMD_SIB_2, self.old_sib)
            if cmd in (CMD_SIB_2, CMD_WD_0, CMD_WD_1):
                wval = self._compute_amo_write(f7, self.old_mem, rs2)
                return emit_w(CMD_WD_0, CMD_WD_1, CMD_WD_2, wval)
            if cmd in (CMD_WD_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, self.old_mem)
            return self._emit_pc_advance(next_pc_seq)

        # --- Zicsr + SYSTEM ---
        if op == 0x73:
            if f3 & 3:
                old_csr = self._read_csr(csrno)
                src = rs1_i if (f3 & 4) else rs1
                m = f3 & 3
                if m == 1: wval = src
                elif m == 2: wval = old_csr | src
                else: wval = old_csr & u32(~src)
                if cmd in (CMD_FETCH_LO, CMD_SYS_SEL, CMD_EA_0, CMD_EA_1):
                    return emit_w(CMD_EA_0, CMD_EA_1, CMD_EA_2, wval)
                if cmd in (CMD_EA_2, CMD_RD_0, CMD_RD_1) and rd != 0:
                    return emit_w(CMD_RD_0, CMD_RD_1, CMD_RD_2, old_csr)
                if csrno == 0x140 and cmd in (CMD_EA_2, CMD_RD_2) and self.uart_rx != 0xFFFFFFFF:
                    return encode_tok(CMD_UART_ACK, 0)
                if csrno == 0x139 and cmd in (CMD_EA_2, CMD_RD_2):
                    return encode_tok(CMD_UART_TX, self.ea & 0xFF)
                if csrno in CSR_TO_SYS and csrno != 0xC00 and cmd in (CMD_EA_2, CMD_RD_2, CMD_CSR_0, CMD_CSR_1):
                    return emit_w(CMD_CSR_0, CMD_CSR_1, CMD_CSR_2, self.ea)
                return self._emit_pc_advance(next_pc_seq)
            elif f3 == 0:
                if (csrno & 0xFF) == 0x02:  # MRET
                    return encode_tok(CMD_SYS_SEL, SYS_PHASE | (PHASE_MRET_EA << 4))
                if csrno in (0, 1):  # ECALL / EBREAK
                    return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
                if csrno == 0x105:  # WFI
                    return self._emit_pc_advance(next_pc_seq)

        # Illegal opcode -> trap 2
        return encode_tok(CMD_SYS_SEL, SYS_MEPC | (PHASE_TRAP_MEPC << 4))

    def _target_pc(self, phase: int) -> int:
        if phase == PHASE_TRAP_JUMP:
            return self.sys[SYS_MTVEC]
        if phase == PHASE_MRET_JUMP:
            return self.sys[SYS_MEPC]
        op = self.ir & 0x7F
        if op == 0x67:
            return self.ea
        _, npc, _, _ = self._compute_alu_and_nextpc()
        return npc

    def _trap_mcause(self, is_irq: int) -> int:
        if is_irq:
            return 0x80000007
        op = self.ir & 0x7F
        csrno = (self.ir >> 20) & 0xFFF
        if op == 0x73 and ((self.ir >> 12) & 7) == 0:
            if csrno == 0:
                return 11 if (self.sys[SYS_EXTRAFLAGS] & 3) else 8
            if csrno == 1:
                return 3
        if op == 0x03: return 5
        if op in (0x23, 0x2F): return 7
        return 2

    def _trap_mtval(self, is_irq: int) -> int:
        if is_irq: return 0
        mc = self._trap_mcause(0)
        if mc in (5, 7): return self.ea
        return self.pc


def load_linux_ram(image_path: str, dtb_h_path: str, cmdline: str = "console=hvc0 rdinit=/bin/sh") -> tuple[bytearray, int]:
    """Load unmodified Linux 6.1.14 Image + default DTB into 10 MB RAM identically to mini-rv32ima.c."""
    import re
    ram = bytearray(RAM_SIZE)
    with open(image_path, "rb") as f:
        img = f.read()
    ram[:len(img)] = img
    with open(dtb_h_path, "r") as f:
        txt = f.read()
    hex_vals = re.findall(r"0x[0-9a-fA-F]+", txt.split("{", 1)[1].split("}", 1)[0])
    dtb = bytearray(int(h, 16) for h in hex_vals)
    # sizeof(struct MiniRV32IMAState) = 48 * 4 = 192 bytes
    dtb_ptr = RAM_SIZE - len(dtb) - 192
    # Patch cmdline at +0xc0 (54 bytes, zero-padded like C strncpy!)
    cb = cmdline.encode("ascii")[:53]
    dtb[0xC0 : 0xC0 + 54] = cb.ljust(54, b"\x00")
    # Patch validram at +0x13c (big-endian uint32)
    if struct.unpack_from("<I", dtb, 0x13C)[0] == 0x00C0FF03:
        struct.pack_into(">I", dtb, 0x13C, dtb_ptr)
    ram[dtb_ptr : dtb_ptr + len(dtb)] = dtb
    return ram, RAM_BASE + dtb_ptr


if __name__ == "__main__":
    import os
    base = os.environ.get("MINI_RV32IMA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini-rv32ima", "mini-rv32ima"))
    ram, dtb_pa = load_linux_ram(f"{base}/Image", f"{base}/default64mbdtc.h")
    cpu = QwenLinuxRef(ram, timer_period=64)
    cpu.regs[10] = 0
    cpu.regs[11] = dtb_pa

    tok = encode_tok(CMD_FETCH_LO, 0)
    t0 = time.time()
    # Run past Linux 6.1.14 boot banner (~2.2M instructions)
    target_insns = 2_200_000
    last_tx = 0
    while cpu.total_insns < target_insns and not cpu.halted:
        tok = cpu.step_token(tok)
        if len(cpu.tx_chars) > last_tx:
            s = bytes(cpu.tx_chars[last_tx:]).decode("latin1")
            print(s, end="", flush=True)
            last_tx = len(cpu.tx_chars)
    dt = time.time() - t0
    print(f"\n[rv32ima_spec] {cpu.total_insns:,} insns | {cpu.total_tokens:,} tokens "
          f"({cpu.total_tokens / max(1, cpu.total_insns):.2f} tok/insn) | {dt:.1f}s | pc=0x{cpu.pc:08x}")
