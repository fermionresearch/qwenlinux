#!/usr/bin/env python3
"""
rv32ima_compiler.py — Complete 46-Layer QwenLinux Neural Compiler.

Compiles a full 32-bit RV32IMA + Zicsr + Machine-Mode Traps + MRET + 64-bit CLINT Timer
+ hvc0 UART + 10.0 MB Pure-Binary Gated DeltaNet RAM computer directly into the weights
of an UNMODIFIED HuggingFace `Qwen3_5ForCausalLM` (22 compiled CPU layers L0..L21 +
24 unmodified stock Qwen/Qwen3.5-0.8B layers L22..L45 = 46 layers total, 8.87B dense params / 17.75 GB bf16).
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import time
import torch
from transformers import AutoTokenizer, DynamicCache, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qwen_hdl import (
    BALLAST_VAL,
    GDNBuilder,
    MLPBuilder,
    WireSpace,
    compile_adder32_into_builders,
    compile_shifter32_into_builders,
    encode_ram_word64_to_gdn_state,
    encode_word32_to_gdn_state,
    init_cpu_rmsnorm,
)
from rv32ima_spec import (
    CMD_CSR_0, CMD_CSR_1, CMD_CSR_2,
    CMD_EA_0, CMD_EA_1, CMD_EA_2,
    CMD_FETCH_LO, CMD_HALT,
    CMD_MD_HI_0, CMD_MD_HI_1, CMD_MD_HI_2,
    CMD_MD_LO_0, CMD_MD_LO_1, CMD_MD_LO_2,
    CMD_PC_HI, CMD_PC_MID,
    CMD_RD_0, CMD_RD_1, CMD_RD_2,
    CMD_SIB_0, CMD_SIB_1, CMD_SIB_2,
    CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, CMD_SYS_SEL,
    CMD_UART_ACK, CMD_UART_RX, CMD_UART_TX,
    CMD_WD_0, CMD_WD_1, CMD_WD_2,
    CPU_VOCAB_BASE,
    CSR_TO_SYS,
    PHASE_LR_XFLG,
    PHASE_MRET_EA, PHASE_MRET_JUMP, PHASE_MRET_MSTA, PHASE_MRET_XFLG,
    PHASE_NONE,
    PHASE_TICK_CYC, PHASE_TICK_MIP, PHASE_TICK_TMH, PHASE_TICK_TML,
    PHASE_TRAP_JUMP, PHASE_TRAP_MCAU, PHASE_TRAP_MEPC, PHASE_TRAP_MSTA, PHASE_TRAP_MTVL, PHASE_TRAP_XFLG,
    RAM_BASE, RAM_SIZE,
    SYS_CYCLEL, SYS_EXTRAFLAGS, SYS_MCAUSE, SYS_MEPC, SYS_MIE,
    SYS_MIP, SYS_MSCRATCH, SYS_MSTATUS, SYS_MTVAL, SYS_MTVEC,
    SYS_TIMERH, SYS_TIMERL, SYS_TIMERMATCHH, SYS_TIMERMATCHL,
    QwenLinuxRef, decode_tok, encode_tok, load_linux_ram,
)

# Value-head indices inside L12.gdn (128 value heads, 16 key heads, ratio=8)
VH_REG_RS1  = 0
VH_REG_RS2  = 8
VH_SYS_BASE = 16  # 16..29 = SYS[0..13] (mstatus..extraflags)
VH_MD_HI    = 32
VH_MD_LO    = 33
VH_UART_RX  = 34
VH_MD_INIT  = 36
VH_MD_BIT   = 37
VH_TICK_RC  = 40
VH_MD_RC    = 41
# Read-only mirrors of SYS registers for orthogonal multi-bus output
VH_MIR_MSTATUS_D = 48
VH_MIR_TMATCHL_D = 49
VH_MIR_TIMERH_A  = 50
VH_MIR_TMATCHH_B = 51
VH_MIR_MIP_E     = 52
VH_MIR_MSTATUS_F = 53
VH_MIR_MIE_F     = 54
VH_MIR_MIP_F     = 55
VH_MIR_UARTRX_F  = 56

# CSR index order matching CSR_HIT[0..12]
CSR_LIST = [0x300, 0x304, 0x305, 0x340, 0x341, 0x342, 0x343, 0x344, 0xC00, 0xF11, 0x301, 0x139, 0x140]

# Action indices (L20 -> L21)
ACT_FETCH_LO   = 0
ACT_PC_MID     = 1
ACT_PC_HI      = 2
ACT_RD_0       = 3
ACT_RD_1       = 4
ACT_RD_2       = 5
ACT_EA_0       = 6
ACT_EA_1       = 7
ACT_EA_2       = 8
ACT_SIB_0      = 9
ACT_SIB_1      = 10
ACT_SIB_2      = 11
ACT_WD_0       = 12
ACT_WD_1       = 13
ACT_WD_2       = 14
ACT_CSR_0      = 15
ACT_CSR_1      = 16
ACT_CSR_2      = 17
ACT_MD_HI_0    = 18
ACT_MD_HI_1    = 19
ACT_MD_HI_2    = 20
ACT_MD_LO_0    = 21
ACT_MD_LO_1    = 22
ACT_MD_LO_2    = 23
ACT_SYS_0      = 24
ACT_SYS_1      = 25
ACT_SYS_2      = 26
ACT_SYS_SEL    = 27
ACT_UART_TX    = 28
ACT_UART_ACK   = 29
ACT_HALT       = 30
NUM_ACTS       = 31

ACT_TO_CMD = [
    CMD_FETCH_LO, CMD_PC_MID, CMD_PC_HI,
    CMD_RD_0, CMD_RD_1, CMD_RD_2,
    CMD_EA_0, CMD_EA_1, CMD_EA_2,
    CMD_SIB_0, CMD_SIB_1, CMD_SIB_2,
    CMD_WD_0, CMD_WD_1, CMD_WD_2,
    CMD_CSR_0, CMD_CSR_1, CMD_CSR_2,
    CMD_MD_HI_0, CMD_MD_HI_1, CMD_MD_HI_2,
    CMD_MD_LO_0, CMD_MD_LO_1, CMD_MD_LO_2,
    CMD_SYS_0, CMD_SYS_1, CMD_SYS_2, CMD_SYS_SEL,
    CMD_UART_TX, CMD_UART_ACK, CMD_HALT,
]


class ReusePool:
    """Explicitly cleared dead wires that later layers can safely allocate from."""

    def __init__(self, cols: list[int]):
        self.cols = list(cols)
        self.ptr = 0

    def take(self, n: int) -> list[int]:
        assert self.ptr + n <= len(self.cols), f"ReusePool exhausted: need {self.ptr + n} > {len(self.cols)}"
        out = self.cols[self.ptr : self.ptr + n]
        self.ptr += n
        return out

    def take1(self) -> int:
        return self.take(1)[0]


class QwenLinuxWires:
    """Exact wire allocation fitting inside d_cpu = 1280 (H = 2304 with Qwen3.5-0.8B; 1,244/1,280 wires used)."""

    def __init__(self, d_base: int, d_cpu: int = 1152):
        ws = WireSpace(d_base=d_base, d_cpu=d_cpu)
        self.ws = ws

        # ---- Persistent inputs (L0..L21) ----
        self.TOK_CMD  = ws.alloc("TOK_CMD", 5)
        self.TOK_DATA = ws.alloc("TOK_DATA", 11)
        self.PC       = ws.alloc("PC", 32)
        self.EA       = ws.alloc("EA", 32)
        self.IR       = ws.alloc("IR", 32)
        self.OLD_MEM  = ws.alloc("OLD_MEM", 32)
        self.OLD_SIB  = ws.alloc("OLD_SIB", 32)
        self.PHASE    = ws.alloc("PHASE", 6)       # bits[4:0]=phase, bit[5]=trap_is_irq
        self.EA_IS_RAM = ws.alloc1("EA_IS_RAM")
        self.EA_IS_MMIO = ws.alloc1("EA_IS_MMIO")
        self.CMD1H    = ws.alloc("CMD1H", 32)

        # ---- Phase-1 wires (LIVE ONLY L0..L11 -> cleared in L12.mlp & reused in L13..L21!) ----
        self.SIB      = ws.alloc("SIB", 32)
        self.WDATA    = ws.alloc("WDATA", 32)
        self.C0_FETCH = ws.alloc1("C0_FETCH")
        self.C0_EA2   = ws.alloc1("C0_EA2")
        self.C0_WD2   = ws.alloc1("C0_WD2")
        self.C0_SYSSEL = ws.alloc1("C0_SYSSEL")
        self.PHASE_IN_L0 = ws.alloc("PHASE_IN_L0", 6)
        self.PHASE_WE_L0 = ws.alloc1("PHASE_WE_L0")
        self.RAM_RE   = ws.alloc1("RAM_RE")
        self.RAM_WE   = ws.alloc1("RAM_WE")
        self.RAM_LEN  = ws.alloc("RAM_LEN", 10)
        self.RAM_KEY  = ws.alloc("RAM_KEY", 10)
        self.RAM_HEAD = ws.alloc("RAM_HEAD", 7)
        self.WR_EVEN  = ws.alloc("WR_EVEN", 32)
        self.WR_ODD   = ws.alloc("WR_ODD", 32)
        self.RAM_EVEN = ws.alloc("RAM_EVEN", 32)
        self.RAM_ODD  = ws.alloc("RAM_ODD", 32)
        self.SYS_IDX  = ws.alloc("SYS_IDX", 4)
        self.REG_WE   = ws.alloc1("REG_WE")
        self.SYS_WEN  = ws.alloc("SYS_WEN", 14)
        self.BUS1_SEL = ws.alloc("BUS1_SEL", 15)
        self.BUS2_SEL = ws.alloc("BUS2_SEL", 2)
        self.IS_TICK_MIP  = ws.alloc1("IS_TICK_MIP")
        self.NOT_TICK_MIP = ws.alloc1("NOT_TICK_MIP")
        self.MD_INIT_IN   = ws.alloc1("MD_INIT_IN")
        self.MD_INIT_WE   = ws.alloc1("MD_INIT_WE")
        self.MD_RC_PULSE  = ws.alloc1("MD_RC_PULSE")
        self.TICK_RESET   = ws.alloc1("TICK_RESET")
        self.UART_RX_WE   = ws.alloc1("UART_RX_WE")
        self.UART_RX_IN   = ws.alloc("UART_RX_IN", 32)

        self.dead_after_L12_gdn = (
            self.SIB + self.WDATA + [self.C0_FETCH, self.C0_EA2, self.C0_WD2, self.C0_SYSSEL]
            + self.PHASE_IN_L0 + [self.PHASE_WE_L0, self.RAM_RE, self.RAM_WE]
            + self.RAM_LEN + self.RAM_KEY + self.RAM_HEAD
            + self.WR_EVEN + self.WR_ODD + self.RAM_EVEN + self.RAM_ODD
            + self.SYS_IDX + [self.REG_WE] + self.SYS_WEN + self.BUS1_SEL + self.BUS2_SEL
            + [self.IS_TICK_MIP, self.NOT_TICK_MIP, self.MD_INIT_IN, self.MD_INIT_WE,
               self.MD_RC_PULSE, self.TICK_RESET, self.UART_RX_WE] + self.UART_RX_IN
        )  # 315 wires cleared in L12.mlp and reused in L13..L21!

        # ---- L11.mlp persistent flags (used through L21) ----
        self.CSR_HIT   = ws.alloc("CSR_HIT", 13)
        self.EA_TMATCHL = ws.alloc1("EA_TMATCHL")
        self.EA_TMATCHH = ws.alloc1("EA_TMATCHH")
        self.EA_TIMERL  = ws.alloc1("EA_TIMERL")
        self.EA_TIMERH  = ws.alloc1("EA_TIMERH")
        self.EA_UARTLSR = ws.alloc1("EA_UARTLSR")
        self.EA_SYSCON  = ws.alloc1("EA_SYSCON")
        self.RD_NZ      = ws.alloc1("RD_NZ")
        self.CSR_WRITABLE = ws.alloc1("CSR_WRITABLE")  # csrno in CSR_TO_SYS and != 0xC00

        # ---- L12.gdn outputs ----
        self.BUS_A = ws.alloc("BUS_A", 32)
        self.BUS_B = ws.alloc("BUS_B", 32)
        self.BUS_C = ws.alloc("BUS_C", 32)
        self.BUS_D = ws.alloc("BUS_D", 32)
        self.BUS_E = ws.alloc("BUS_E", 32)
        self.BUS_F = ws.alloc("BUS_F", 32)
        self.MSTATUS_MIE   = ws.alloc1("MSTATUS_MIE")
        self.MIE_MTIE      = ws.alloc1("MIE_MTIE")
        self.MIP_MTIP      = ws.alloc1("MIP_MTIP")
        self.MD_INIT       = ws.alloc1("MD_INIT")
        self.MD_BIT        = ws.alloc1("MD_BIT")
        self.TICK_RC_VAL   = ws.alloc1("TICK_RC_VAL")
        self.MD_RC_VAL     = ws.alloc1("MD_RC_VAL")
        self.UART_RX_EMPTY = ws.alloc1("UART_RX_EMPTY")

        # ---- L12.mlp decoded control + IMM + MEM_VAL ----
        self.OP_LUI    = ws.alloc1("OP_LUI")
        self.OP_AUIPC  = ws.alloc1("OP_AUIPC")
        self.OP_JAL    = ws.alloc1("OP_JAL")
        self.OP_JALR   = ws.alloc1("OP_JALR")
        self.OP_BRANCH = ws.alloc1("OP_BRANCH")
        self.OP_LOAD   = ws.alloc1("OP_LOAD")
        self.OP_STORE  = ws.alloc1("OP_STORE")
        self.OP_OPIMM  = ws.alloc1("OP_OPIMM")
        self.OP_OP     = ws.alloc1("OP_OP")
        self.OP_MULDIV = ws.alloc1("OP_MULDIV")
        self.OP_FENCE  = ws.alloc1("OP_FENCE")
        self.OP_SYSTEM = ws.alloc1("OP_SYSTEM")
        self.OP_AMO    = ws.alloc1("OP_AMO")
        self.OP_ILLEGAL = ws.alloc1("OP_ILLEGAL")
        self.F3_1H     = ws.alloc("F3_1H", 8)
        self.IS_SUB_OP = ws.alloc1("IS_SUB_OP")
        self.IS_SRA_OP = ws.alloc1("IS_SRA_OP")
        self.SYS_IS_CSR   = ws.alloc1("SYS_IS_CSR")
        self.SYS_IS_MRET  = ws.alloc1("SYS_IS_MRET")
        self.SYS_IS_ECALL = ws.alloc1("SYS_IS_ECALL")
        self.SYS_IS_EBRK  = ws.alloc1("SYS_IS_EBRK")
        self.SYS_IS_WFI   = ws.alloc1("SYS_IS_WFI")
        self.AMO_LR   = ws.alloc1("AMO_LR")
        self.AMO_SC   = ws.alloc1("AMO_SC")
        self.AMO_SWAP = ws.alloc1("AMO_SWAP")
        self.AMO_ADD  = ws.alloc1("AMO_ADD")
        self.AMO_XOR  = ws.alloc1("AMO_XOR")
        self.AMO_AND  = ws.alloc1("AMO_AND")
        self.AMO_OR   = ws.alloc1("AMO_OR")
        self.AMO_MIN  = ws.alloc1("AMO_MIN")
        self.AMO_MAX  = ws.alloc1("AMO_MAX")
        self.AMO_MINU = ws.alloc1("AMO_MINU")
        self.AMO_MAXU = ws.alloc1("AMO_MAXU")
        self.MD_IS_DIV = ws.alloc1("MD_IS_DIV")
        self.MD_A_NEG  = ws.alloc1("MD_A_NEG")
        self.MD_B_NEG  = ws.alloc1("MD_B_NEG")
        self.MD_DONE   = ws.alloc1("MD_DONE")
        self.TICK_DUE  = ws.alloc1("TICK_DUE")
        self.RS2_ZERO  = ws.alloc1("RS2_ZERO")
        self.MD_OVF    = ws.alloc1("MD_OVF")
        self.PHASE_1H  = ws.alloc("PHASE_1H", 16)
        self.IMM       = ws.alloc("IMM", 32)
        self.MEM_VAL   = ws.alloc("MEM_VAL", 32)  # LD_VAL on OP_LOAD, ST_VAL on OP_STORE!
        self.CSR_OLD   = ws.alloc("CSR_OLD", 32)  # BUS_C | 0xF11_const | 0x301_const (exact read_csr!)

        # ---- ReusePool #1: 315 wires cleared in L12.mlp -> used by L13..L18 ----
        p1 = ReusePool(self.dead_after_L12_gdn)
        self.A0    = p1.take(32)
        self.B0    = p1.take(32)
        self.SUB0  = p1.take1()
        self.SHM0  = p1.take(2)
        self.A1    = p1.take(32)
        self.B1    = p1.take(32)
        self.SUB1  = p1.take1()
        self.MD_LO_ZERO = p1.take1()
        self.MATCH_NZ   = p1.take1()
        self.SC_FAIL    = p1.take1()
        self.SYSCON_OFF = p1.take1()  # EA==0x11100000 & WDATA==0x5555 (checked in L12 before WDATA cleared!)
        # Remaining 180 wires in p1 -> ALU outputs!
        self.SUM0  = p1.take(32)
        self.COUT0 = p1.take1()
        self.LTU0  = p1.take1()
        self.LTS0  = p1.take1()
        self.EQ0   = p1.take1()
        self.AND0  = p1.take(32)
        self.OR0   = p1.take(32)
        self.XOR0  = p1.take(32)
        self.SH0   = p1.take(32)
        self.SUM1  = ws.alloc("SUM1", 32)
        self.COUT1 = ws.alloc1("COUT1")
        self.LTU1  = ws.alloc1("LTU1")
        self.LTS1  = ws.alloc1("LTS1")
        self.EQ1   = ws.alloc1("EQ1")
        # Note: p1 still has 16 wires left; allocate L19..L21 from fresh wires + ReusePool #2 (cleared in L18!)

        # ---- L19..L21 wires ----
        self.RES   = ws.alloc("RES", 32)
        self.NPC   = ws.alloc("NPC", 32)
        self.PC_P4 = ws.alloc("PC_P4", 32)
        self.BR_TAKEN   = ws.alloc1("BR_TAKEN")
        self.TMR_FIRE   = ws.alloc1("TMR_FIRE")
        self.IRQ_NOW    = ws.alloc1("IRQ_NOW")
        self.MD_BIT_OUT = ws.alloc1("MD_BIT_OUT")
        self.TRAP_TRIG  = ws.alloc1("TRAP_TRIG")
        self.PC_HI_DIFF  = ws.alloc1("PC_HI_DIFF")
        self.PC_MID_DIFF = ws.alloc1("PC_MID_DIFF")
        self.ACT         = ws.alloc("ACT", NUM_ACTS)
        self.SYS_SEL_D11 = ws.alloc("SYS_SEL_D11", 11)
        self.EXTRA_B10   = ws.alloc1("EXTRA_B10")
        self.OUT_CMD     = ws.alloc("OUT_CMD", 5)
        self.OUT_DATA    = ws.alloc("OUT_DATA", 11)
        self.WDATA_IS_5555 = ws.alloc1("WDATA_IS_5555")
        # Command-group helper wires (computed in L18 to keep L19 super compact!)
        self.G_EA_PH   = ws.alloc1("G_EA_PH")    # FETCH_LO | SYS_SEL | EA_0 | EA_1
        self.G_RD_EA   = ws.alloc1("G_RD_EA")    # EA_2 | RD_0 | RD_1
        self.G_RD_WD   = ws.alloc1("G_RD_WD")    # WD_2 | RD_0 | RD_1
        self.G_SIB_PH  = ws.alloc1("G_SIB_PH")   # EA_2 | SIB_0 | SIB_1
        self.G_WD_SIB  = ws.alloc1("G_WD_SIB")   # SIB_2 | WD_0 | WD_1
        self.G_WD_EA   = ws.alloc1("G_WD_EA")    # EA_2 | WD_0 | WD_1
        self.G_CSR_PH  = ws.alloc1("G_CSR_PH")   # RD_2 | CSR_0 | CSR_1
        self.G_MDHI_PH = ws.alloc1("G_MDHI_PH")  # MD_LO_2 | MD_HI_0 | MD_HI_1
        self.G_MDLO_PH = ws.alloc1("G_MDLO_PH")  # MD_HI_2 | MD_LO_0 | MD_LO_1
        self.MD_NEG_XOR = ws.alloc1("MD_NEG_XOR")  # MD_A_NEG ^ MD_B_NEG
        self.MD_CORNER  = ws.alloc1("MD_CORNER")   # MD_IS_DIV & (RS2_ZERO | MD_OVF)
        self.TML_ZERO   = ws.alloc1("TML_ZERO")    # BUS_C == 0 (for PHASE_TICK_TML wrap check!)


def compile_L0(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L0: PC_LO/MID/HI, EA, SIB, WDATA (conv1d) + RAM address/enable/write-pair mux."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)

    g = GDNBuilder(layer.linear_attn, ws, dtype)
    for kh in range(4):
        g.set_static_qk(kh, 0)

    # vh=0: PC_LO = PC[2..12] (11b, written on CMD_FETCH_LO)
    g.set_v_bits32(0, W.TOK_DATA)
    g.set_b_cmd_match(0, W.TOK_CMD, CMD_FETCH_LO)
    g.set_z_always(0)
    g.set_out_bits32(0, W.PC[2:13])

    # vh=1: PC_MID = PC[13..23] (11b, written on CMD_PC_MID)
    g.set_v_bits32(1, W.TOK_DATA)
    g.set_b_cmd_match(1, W.TOK_CMD, CMD_PC_MID)
    g.set_z_always(1)
    g.set_out_bits32(1, W.PC[13:24])

    # vh=2: PC_HI = PC[24..31] (8b, written on CMD_PC_HI)
    g.set_v_bits32(2, W.TOK_DATA[:8])
    g.set_b_cmd_match(2, W.TOK_CMD, CMD_PC_HI)
    g.set_z_always(2)
    g.set_out_bits32(2, W.PC[24:32])

    # vh=8: EA[32] (conv1d w32, written on CMD_EA_2)
    g.set_v_conv_w32(8, W.TOK_DATA)
    g.set_b_cmd_match(8, W.TOK_CMD, CMD_EA_2)
    g.set_z_always(8)
    g.set_out_bits32(8, W.EA)

    # vh=16: SIB[32] (conv1d w32, written on CMD_SIB_2)
    g.set_v_conv_w32(16, W.TOK_DATA)
    g.set_b_cmd_match(16, W.TOK_CMD, CMD_SIB_2)
    g.set_z_always(16)
    g.set_out_bits32(16, W.SIB)

    # vh=24: WDATA[32] (conv1d w32, written on CMD_WD_2)
    g.set_v_conv_w32(24, W.TOK_DATA)
    g.set_b_cmd_match(24, W.TOK_CMD, CMD_WD_2)
    g.set_z_always(24)
    g.set_out_bits32(24, W.WDATA)

    # ---- L0.mlp ----
    b = MLPBuilder(layer.mlp, ws, dtype)
    b.add_eq_const(W.TOK_CMD, CMD_FETCH_LO, [(W.C0_FETCH, 1.0), (W.RAM_RE, 1.0), (W.PHASE_WE_L0, 1.0)])
    b.add_eq_const(W.TOK_CMD, CMD_EA_2,     [(W.C0_EA2, 1.0)])
    b.add_eq_const(W.TOK_CMD, CMD_WD_2,     [(W.C0_WD2, 1.0)])
    b.add_eq_const(W.TOK_CMD, CMD_SYS_SEL,  [(W.C0_SYSSEL, 1.0), (W.PHASE_WE_L0, 1.0)])
    # PHASE_IN_L0[0..5] = TOK_DATA[4..9] when TOK_CMD == CMD_SYS_SEL (else 0 on FETCH_LO!)
    for i in range(6):
        b.add_eq_const(W.TOK_CMD, CMD_SYS_SEL, [(W.PHASE_IN_L0[i], 1.0)], extra_pos=[W.TOK_DATA[4 + i]])

    # EA_IS_RAM = (EA[31:24] == 0x80) & (EA[23:20] < 10)
    # Check EA[31:24]==0x80: EA[31]=1, EA[30:24]=0, plus 8*EA[23]+4*EA[22]+2*EA[21]+EA[20] <= 9
    # Combine into 1 step: 16*(EA[31] - sum(EA[24..30])) - (8*EA[23]+4*EA[22]+2*EA[21]+EA[20]) > 6.5!
    # Check: if EA[31:24]==0x80 and nib<=9: 16 - nib >= 7 > 6.5! If nib>=10: 16 - nib <= 6 < 6.5! If EA[31:24]!=0x80: <= 0 < 6.5!
    ram_terms = (
        [(W.EA[31], 16.0)]
        + [(W.EA[k], -16.0) for k in range(24, 31)]
        + [(W.EA[23], -8.0), (W.EA[22], -4.0), (W.EA[21], -2.0), (W.EA[20], -1.0)]
    )
    b.add_step(ram_terms, 6.5, [(W.EA_IS_RAM, 1.0)])
    # RAM_RE += (TOK_CMD==EA_2 & EA_IS_RAM); RAM_WE = (TOK_CMD==WD_2 & EA_IS_RAM)
    # Wait: EA_IS_RAM isn't ready until AFTER L0.mlp! So encode the exact condition directly using ram_terms!
    ea2_terms = [(W.TOK_CMD[k], 32.0 if ((CMD_EA_2 >> k) & 1) else -32.0) for k in range(5)]
    ea2_pop = bin(CMD_EA_2).count("1")
    b.add_step(ram_terms + ea2_terms, 6.5 + 32.0 * ea2_pop, [(W.RAM_RE, 1.0)])
    wd2_terms = [(W.TOK_CMD[k], 32.0 if ((CMD_WD_2 >> k) & 1) else -32.0) for k in range(5)]
    wd2_pop = bin(CMD_WD_2).count("1")
    b.add_step(ram_terms + wd2_terms, 6.5 + 32.0 * wd2_pop, [(W.RAM_WE, 1.0)])

    # EA_IS_MMIO: 0x10000000 <= EA < 0x12000000 -> EA[31:25] == 0b0001000 (0x10 or 0x11)!
    b.add_eq_const(W.EA[25:32], 0x08, [(W.EA_IS_MMIO, 1.0)])
    # WDATA == 0x5555 (for SYSCON poweroff, checked before WDATA is cleared in L12!)
    b.add_eq_const(W.WDATA, 0x5555, [(W.WDATA_IS_5555, 1.0)])

    # RAM_KEY[0..9] = (CMD==FETCH ? PC[3..12] : (CMD==EA2|WD2 ? EA[3..12] : 0))
    for i in range(10):
        b.add_eq_const(W.TOK_CMD, CMD_FETCH_LO, [(W.RAM_KEY[i], 1.0)], extra_pos=[W.PC[3 + i]])
        b.add_eq_const(W.TOK_CMD, CMD_EA_2,     [(W.RAM_KEY[i], 1.0)], extra_pos=[W.EA[3 + i]])
        b.add_eq_const(W.TOK_CMD, CMD_WD_2,     [(W.RAM_KEY[i], 1.0)], extra_pos=[W.EA[3 + i]])
    # RAM_HEAD[0..6] = addr[13..19]
    for i in range(7):
        b.add_eq_const(W.TOK_CMD, CMD_FETCH_LO, [(W.RAM_HEAD[i], 1.0)], extra_pos=[W.PC[13 + i]])
        b.add_eq_const(W.TOK_CMD, CMD_EA_2,     [(W.RAM_HEAD[i], 1.0)], extra_pos=[W.EA[13 + i]])
        b.add_eq_const(W.TOK_CMD, CMD_WD_2,     [(W.RAM_HEAD[i], 1.0)], extra_pos=[W.EA[13 + i]])
    # RAM_LEN[L] (L=0..9): active iff (FETCH & PC[23:20]==L) or ((EA2|WD2) & EA[31:24]==0x80 & EA[23:20]==L)
    for L in range(10):
        # PC fetch (PC is always in 0x80000000..0x809FFFFC)
        b.add_eq_const(W.TOK_CMD + W.PC[20:24], CMD_FETCH_LO | (L << 5), [(W.RAM_LEN[L], 1.0)])
        # EA read/write
        b.add_eq_const(W.TOK_CMD + W.EA[20:32], CMD_EA_2 | (L << 5) | (0x80 << 9), [(W.RAM_LEN[L], 1.0)])
        b.add_eq_const(W.TOK_CMD + W.EA[20:32], CMD_WD_2 | (L << 5) | (0x80 << 9), [(W.RAM_LEN[L], 1.0)])

    # WR_EVEN = EA[2] ? SIB : WDATA ; WR_ODD = EA[2] ? WDATA : SIB
    b.add_mux_word(W.EA[2], W.WDATA, W.SIB, W.WR_EVEN)
    b.add_mux_word(W.EA[2], W.SIB, W.WDATA, W.WR_ODD)
    b.commit()
    return b.n


def compile_L1_L10_ram(layers, W: QwenLinuxWires, dtype: torch.dtype):
    """L1..L10: 10 x 1.0 MB = 10.0 MB Pure-Binary 64-bit-pair GDN RAM."""
    ws = W.ws
    for L in range(10):
        layer = layers[1 + L]
        init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
        init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
        g = GDNBuilder(layer.linear_attn, ws, dtype)
        g.compile_ram_layer_64bit(
            layer_en_wire=W.RAM_LEN[L],
            ram_re_wire=W.RAM_RE,
            ram_we_wire=W.RAM_WE,
            key_bits10=W.RAM_KEY,
            head_bits7=W.RAM_HEAD,
            wr_even32=W.WR_EVEN,
            wr_odd32=W.WR_ODD,
            out_even32=W.RAM_EVEN,
            out_odd32=W.RAM_ODD,
        )
        # Zero MLP
        with torch.no_grad():
            for p in layer.mlp.parameters():
                p.data.zero_()


def compile_L11(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L11: Latch IR/OLD_MEM/OLD_SIB/SYS_IDX/PHASE + Pre-decode CSR/MMIO/Write-Enables for L12."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)

    g = GDNBuilder(layer.linear_attn, ws, dtype)
    for kh in range(3):
        g.set_static_qk(kh, 0)

    # IR: vh=0 (even, z=~PC[2]), vh=1 (odd, z=PC[2]), written on C0_FETCH
    g.set_v_bits32(0, W.RAM_EVEN)
    g.set_b_cond(0, [(W.C0_FETCH, 64.0)], -32.0)
    g.set_z_cond(0, [(W.PC[2], -1.0)], -0.5)
    g.set_out_bits32(0, W.IR)

    g.set_v_bits32(1, W.RAM_ODD)
    g.set_b_cond(1, [(W.C0_FETCH, 64.0)], -32.0)
    g.set_z_wire(1, W.PC[2])
    g.set_out_bits32(1, W.IR)

    # OLD_MEM: vh=8 (even, z=~EA[2]), vh=9 (odd, z=EA[2]), written on C0_EA2
    g.set_v_bits32(8, W.RAM_EVEN)
    g.set_b_cond(8, [(W.C0_EA2, 64.0)], -32.0)
    g.set_z_cond(8, [(W.EA[2], -1.0)], -0.5)
    g.set_out_bits32(8, W.OLD_MEM)

    g.set_v_bits32(9, W.RAM_ODD)
    g.set_b_cond(9, [(W.C0_EA2, 64.0)], -32.0)
    g.set_z_wire(9, W.EA[2])
    g.set_out_bits32(9, W.OLD_MEM)

    # OLD_SIB: vh=10 (even, z=EA[2]), vh=11 (odd, z=~EA[2]), written on C0_EA2
    g.set_v_bits32(10, W.RAM_EVEN)
    g.set_b_cond(10, [(W.C0_EA2, 64.0)], -32.0)
    g.set_z_wire(10, W.EA[2])
    g.set_out_bits32(10, W.OLD_SIB)

    g.set_v_bits32(11, W.RAM_ODD)
    g.set_b_cond(11, [(W.C0_EA2, 64.0)], -32.0)
    g.set_z_cond(11, [(W.EA[2], -1.0)], -0.5)
    g.set_out_bits32(11, W.OLD_SIB)

    # SYS_IDX[0..3]: vh=16 (written on C0_SYSSEL)
    g.set_v_bits32(16, W.TOK_DATA[:4])
    g.set_b_cond(16, [(W.C0_SYSSEL, 64.0)], -32.0)
    g.set_z_always(16)
    g.set_out_bits32(16, W.SYS_IDX)

    # PHASE[0..5]: vh=17 (written on PHASE_WE_L0 with PHASE_IN_L0)
    g.set_v_bits32(17, W.PHASE_IN_L0)
    g.set_b_cond(17, [(W.PHASE_WE_L0, 64.0)], -32.0)
    g.set_z_always(17)
    g.set_out_bits32(17, W.PHASE)

    # ---- L11.mlp (L_predecode) ----
    b = MLPBuilder(layer.mlp, ws, dtype)
    for c in range(32):
        b.add_eq_const(W.TOK_CMD, c, [(W.CMD1H[c], 1.0)])

    # CSR hits from IR[31:20]
    for i, csrno in enumerate(CSR_LIST):
        outs = [(W.CSR_HIT[i], 1.0)]
        if i < 8:  # writable CSR (0x300..0x344, excludes 0xC00 cyclel)
            outs.append((W.CSR_WRITABLE, 1.0))
        b.add_eq_const(W.IR[20:32], csrno, outs)

    # EA MMIO exact hits
    b.add_eq_const(W.EA, 0x11004000, [(W.EA_TMATCHL, 1.0)])
    b.add_eq_const(W.EA, 0x11004004, [(W.EA_TMATCHH, 1.0)])
    b.add_eq_const(W.EA, 0x1100BFF8, [(W.EA_TIMERL, 1.0)])
    b.add_eq_const(W.EA, 0x1100BFFC, [(W.EA_TIMERH, 1.0)])
    b.add_eq_const(W.EA, 0x10000005, [(W.EA_UARTLSR, 1.0)])
    b.add_eq_const(W.EA, 0x11100000, [(W.EA_SYSCON, 1.0)])

    # RD_NZ = (IR[11:7] != 0); REG_WE = (CMD==RD_2) & RD_NZ
    b.add_or(W.IR[7:12], W.RD_NZ)
    # Direct single-step REG_WE without needing RD_NZ ready: (CMD==RD_2) & (sum(IR[7:12]) >= 1)
    rd2_g = [(W.TOK_CMD[k], 16.0 if ((CMD_RD_2 >> k) & 1) else -16.0) for k in range(5)]
    rd2_p = bin(CMD_RD_2).count("1")
    b.add_step(rd2_g + [(w, 1.0) for w in W.IR[7:12]], 16.0 * rd2_p + 0.5, [(W.REG_WE, 1.0)])

    # SYS_WEN[0..13] (note: CMD_SYS_2 & SYS_IDX==i, CMD_CSR_2 & CSR_HIT[i], CMD_WD_2 & EA_TMATCHL/H are mutually exclusive!)
    for i in range(14):
        b.add_eq_const(W.TOK_CMD + W.SYS_IDX, CMD_SYS_2 | (i << 5), [(W.SYS_WEN[i], 1.0)])
        if i < 8:
            b.add_eq_const(W.TOK_CMD + W.IR[20:32], CMD_CSR_2 | (CSR_LIST[i] << 5), [(W.SYS_WEN[i], 1.0)])
    b.add_eq_const(W.TOK_CMD + W.EA, CMD_WD_2 | (0x11004000 << 5), [(W.SYS_WEN[SYS_TIMERMATCHL], 1.0)])
    b.add_eq_const(W.TOK_CMD + W.EA, CMD_WD_2 | (0x11004004 << 5), [(W.SYS_WEN[SYS_TIMERMATCHH], 1.0)])

    # IS_TICK_MIP / NOT_TICK_MIP
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_MIP, [(W.IS_TICK_MIP, 1.0), (W.NOT_TICK_MIP, -1.0)])
    b.add_linear([(ws.ONE, 1.0)], [(W.NOT_TICK_MIP, 1.0)])

    # BUS1_SEL[0..14] (mutually exclusive!)
    # 1. Non-zero phases:
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_CYC,  [(W.BUS1_SEL[SYS_CYCLEL], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_TML,  [(W.BUS1_SEL[SYS_TIMERL], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_MIP,  [(W.BUS1_SEL[SYS_TIMERL], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_TMH,  [(W.BUS1_SEL[SYS_TIMERH], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_TRAP_JUMP, [(W.BUS1_SEL[SYS_MTVEC], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_MRET_JUMP, [(W.BUS1_SEL[SYS_MEPC], 1.0)])
    for ph in (PHASE_TRAP_MCAU, PHASE_TRAP_MSTA, PHASE_TRAP_XFLG, PHASE_MRET_EA, PHASE_MRET_XFLG, PHASE_LR_XFLG):
        b.add_eq_const(W.PHASE[:5], ph, [(W.BUS1_SEL[SYS_EXTRAFLAGS], 1.0)])
    # 2. PHASE == 0:
    #   - SYSTEM (IR[6:0]==0x73) -> CSR_LIST[0..8] or UART_RX (0x140 -> slot 14)
    for i in range(9):
        b.add_eq_const(W.PHASE[:5] + W.IR[:7] + W.IR[20:32], (0x73 << 5) | (CSR_LIST[i] << 12), [(W.BUS1_SEL[i], 1.0)])
    b.add_eq_const(W.PHASE[:5] + W.IR[:7] + W.IR[20:32], (0x73 << 5) | (0x140 << 12), [(W.BUS1_SEL[14], 1.0)])
    #   - LOAD (IR[6:0]==0x03) -> EA_TIMERL / EA_TIMERH
    b.add_eq_const(W.PHASE[:5] + W.IR[:7] + W.EA, (0x03 << 5) | (0x1100BFF8 << 12), [(W.BUS1_SEL[SYS_TIMERL], 1.0)])
    b.add_eq_const(W.PHASE[:5] + W.IR[:7] + W.EA, (0x03 << 5) | (0x1100BFFC << 12), [(W.BUS1_SEL[SYS_TIMERH], 1.0)])
    #   - AMO (IR[6:0]==0x2F) -> EXTRAFLAGS
    b.add_eq_const(W.PHASE[:5] + W.IR[:7], (0x2F << 5), [(W.BUS1_SEL[SYS_EXTRAFLAGS], 1.0)])

    # BUS2_SEL[0] = MSTATUS, BUS2_SEL[1] = TIMERMATCHL
    for ph in (PHASE_TRAP_MSTA, PHASE_MRET_EA, PHASE_MRET_XFLG):
        b.add_eq_const(W.PHASE[:5], ph, [(W.BUS2_SEL[0], 1.0)])
    b.add_eq_const(W.PHASE[:5], PHASE_TICK_MIP, [(W.BUS2_SEL[1], 1.0)])

    # MD_INIT_WE = (CMD==FETCH_LO) | (CMD==MD_LO_2 & TOK_DATA[10])
    b.add_eq_const(W.TOK_CMD, CMD_FETCH_LO, [(W.MD_INIT_WE, 1.0)])
    b.add_eq_const(W.TOK_CMD, CMD_MD_LO_2,  [(W.MD_INIT_WE, 1.0), (W.MD_INIT_IN, 1.0)], extra_pos=[W.TOK_DATA[10]])
    b.add_eq_const(W.TOK_CMD, CMD_MD_LO_2,  [(W.MD_RC_PULSE, 1.0)], extra_neg=[W.TOK_DATA[10]])
    b.add_eq_const(W.TOK_CMD, CMD_SYS_SEL,  [(W.TICK_RESET, 1.0)], extra_pos=[W.TOK_DATA[10]])

    # UART_RX_WE = CMD_UART_RX | CMD_UART_ACK ; UART_RX_IN = (CMD_UART_RX & TOK_DATA[8]) ? zext(TOK_DATA[7:0]) : 0xFFFFFFFF
    b.add_eq_const(W.TOK_CMD, CMD_UART_RX,  [(W.UART_RX_WE, 1.0)])
    b.add_eq_const(W.TOK_CMD, CMD_UART_ACK, [(W.UART_RX_WE, 1.0)])
    # Default 1s on all 32 bits of UART_RX_IN, subtract (1 - TOK_DATA[k]) for k<8 and 1 for k>=8 when (CMD_UART_RX & TOK_DATA[8])!
    for k in range(32):
        b.add_linear([(ws.ONE, 1.0)], [(W.UART_RX_IN[k], 1.0)])
    for k in range(8):
        # Clear bit k if CMD_UART_RX & TOK_DATA[8] & ~TOK_DATA[k]
        b.add_eq_const(W.TOK_CMD, CMD_UART_RX, [(W.UART_RX_IN[k], -1.0)], extra_pos=[W.TOK_DATA[8]], extra_neg=[W.TOK_DATA[k]])
    b.add_eq_const(W.TOK_CMD, CMD_UART_RX, [(W.UART_RX_IN[k], -1.0) for k in range(8, 32)], extra_pos=[W.TOK_DATA[8]])

    b.commit()
    return b.n


def compile_L12(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L12: Dual-port regs[0..31] + 14 SYS regs + MD_HI/LO + UART_RX + RC-timers + IR Decoder + IMM + LD/ST."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)

    g = GDNBuilder(layer.linear_attn, ws, dtype)
    # kh=0 (vh=0): regs[0..31] rs1 = IR[19:15], write rd = IR[11:7]
    g.set_reg32_keys(0, W.IR[15:20], W.IR[7:12])
    g.set_v_conv_w32(VH_REG_RS1, W.TOK_DATA)
    g.set_b_cond(VH_REG_RS1, [(W.REG_WE, 64.0)], -32.0)
    g.set_z_wire(VH_REG_RS1, W.NOT_TICK_MIP)
    g.set_out_bits32(VH_REG_RS1, W.BUS_A)

    # kh=1 (vh=8): regs[0..31] rs2 = IR[24:20], write rd = IR[11:7]
    g.set_reg32_keys(1, W.IR[20:25], W.IR[7:12])
    g.set_v_conv_w32(VH_REG_RS2, W.TOK_DATA)
    g.set_b_cond(VH_REG_RS2, [(W.REG_WE, 64.0)], -32.0)
    g.set_z_wire(VH_REG_RS2, W.NOT_TICK_MIP)
    g.set_out_bits32(VH_REG_RS2, W.BUS_B)

    # Static k=e_0 for kh=2..7 (covers vh=16..63!)
    for kh in range(2, 8):
        g.set_static_qk(kh, 0)

    # SYS[0..13] -> BUS_C via BUS1_SEL[0..13]
    for i in range(14):
        vh = VH_SYS_BASE + i
        g.set_v_conv_w32(vh, W.TOK_DATA)
        g.set_b_cond(vh, [(W.SYS_WEN[i], 64.0)], -32.0)
        g.set_z_wire(vh, W.BUS1_SEL[i])
        g.set_out_bits32(vh, W.BUS_C)

    # Mirrors for multi-bus orthogonal output
    def add_sys_mirror(vh_m: int, sys_i: int, z_wire: int | None, out_wires: list[int], bit_idxs=None):
        g.set_v_conv_w32(vh_m, W.TOK_DATA)
        g.set_b_cond(vh_m, [(W.SYS_WEN[sys_i], 64.0)], -32.0)
        if z_wire is None:
            g.set_z_always(vh_m)
        else:
            g.set_z_wire(vh_m, z_wire)
        g.set_out_bits32(vh_m, out_wires, bit_indices=bit_idxs)

    add_sys_mirror(VH_MIR_MSTATUS_D, SYS_MSTATUS,     W.BUS2_SEL[0],  W.BUS_D)
    add_sys_mirror(VH_MIR_TMATCHL_D, SYS_TIMERMATCHL, W.BUS2_SEL[1],  W.BUS_D)
    add_sys_mirror(VH_MIR_TIMERH_A,  SYS_TIMERH,      W.IS_TICK_MIP,  W.BUS_A)
    add_sys_mirror(VH_MIR_TMATCHH_B, SYS_TIMERMATCHH, W.IS_TICK_MIP,  W.BUS_B)
    add_sys_mirror(VH_MIR_MIP_E,     SYS_MIP,         W.IS_TICK_MIP,  W.BUS_E)
    add_sys_mirror(VH_MIR_MSTATUS_F, SYS_MSTATUS,     None,           [W.MSTATUS_MIE], [3])
    add_sys_mirror(VH_MIR_MIE_F,     SYS_MIE,         None,           [W.MIE_MTIE],    [7])
    add_sys_mirror(VH_MIR_MIP_F,     SYS_MIP,         None,           [W.MIP_MTIP],    [7])

    # MD_HI (vh=32) -> BUS_E when NOT_TICK_MIP
    g.set_v_conv_w32(VH_MD_HI, W.TOK_DATA)
    g.set_b_cond(VH_MD_HI, [(W.CMD1H[CMD_MD_HI_2], 64.0)], -32.0)
    g.set_z_wire(VH_MD_HI, W.NOT_TICK_MIP)
    g.set_out_bits32(VH_MD_HI, W.BUS_E)

    # MD_LO (vh=33) -> BUS_F always
    g.set_v_conv_w32(VH_MD_LO, W.TOK_DATA)
    g.set_b_cond(VH_MD_LO, [(W.CMD1H[CMD_MD_LO_2], 64.0)], -32.0)
    g.set_z_always(VH_MD_LO)
    g.set_out_bits32(VH_MD_LO, W.BUS_F)

    # UART_RX (vh=34 -> BUS_C via BUS1_SEL[14], vh=56 -> bit 31 onto UART_RX_EMPTY)
    g.set_v_bits32(VH_UART_RX, W.UART_RX_IN)
    g.set_b_cond(VH_UART_RX, [(W.UART_RX_WE, 64.0)], -32.0)
    g.set_z_wire(VH_UART_RX, W.BUS1_SEL[14])
    g.set_out_bits32(VH_UART_RX, W.BUS_C)

    g.set_v_bits32(VH_MIR_UARTRX_F, W.UART_RX_IN)
    g.set_b_cond(VH_MIR_UARTRX_F, [(W.UART_RX_WE, 64.0)], -32.0)
    g.set_z_always(VH_MIR_UARTRX_F)
    g.set_out_bits32(VH_MIR_UARTRX_F, [W.UART_RX_EMPTY], bit_indices=[31])

    # MD_INIT (vh=36) & MD_BIT (vh=37)
    g.set_v_bits32(VH_MD_INIT, [W.MD_INIT_IN])
    g.set_b_cond(VH_MD_INIT, [(W.MD_INIT_WE, 64.0)], -32.0)
    g.set_z_always(VH_MD_INIT)
    g.set_out_bits32(VH_MD_INIT, [W.MD_INIT], bit_indices=[0])

    g.set_v_bits32(VH_MD_BIT, [W.TOK_DATA[10]])
    g.set_b_cond(VH_MD_BIT, [(W.CMD1H[CMD_MD_HI_2], 64.0)], -32.0)
    g.set_z_always(VH_MD_BIT)
    g.set_out_bits32(VH_MD_BIT, [W.MD_BIT], bit_indices=[0])

    # RC-oscillator counters: TICK_32 (vh=40, exact bf16!) & MD_32 (vh=41, exact bf16!)
    g.set_rc_counter(VH_TICK_RC, 32.0, W.C0_FETCH, W.TICK_RESET, W.TICK_RC_VAL)
    g.set_rc_counter(VH_MD_RC,   32.0, W.MD_RC_PULSE, W.C0_FETCH, W.MD_RC_VAL)

    # ---- L12.mlp: Clear dead L0..L11 wires + Full RV32IMA Decode + IMM + MEM_VAL + CSR_OLD ----
    b = MLPBuilder(layer.mlp, ws, dtype)
    # 1. Clear all 315 dead L0..L11 wires (315 neurons!)
    for col in W.dead_after_L12_gdn:
        b.add_linear([(col, -1.0)], [(col, 1.0)])

    # 2. Decode PHASE_1H[0..15]
    for ph in range(16):
        b.add_eq_const(W.PHASE[:5], ph, [(W.PHASE_1H[ph], 1.0)])

    # 3. Decode Opcodes (IR[6:0]) & F3_1H[0..7]
    b.add_eq_const(W.IR[:7], 0x37, [(W.OP_LUI, 1.0)])
    b.add_eq_const(W.IR[:7], 0x17, [(W.OP_AUIPC, 1.0)])
    b.add_eq_const(W.IR[:7], 0x6F, [(W.OP_JAL, 1.0)])
    b.add_eq_const(W.IR[:7], 0x67, [(W.OP_JALR, 1.0)])
    b.add_eq_const(W.IR[:7], 0x63, [(W.OP_BRANCH, 1.0)])
    b.add_eq_const(W.IR[:7], 0x03, [(W.OP_LOAD, 1.0)])
    b.add_eq_const(W.IR[:7], 0x23, [(W.OP_STORE, 1.0)])
    b.add_eq_const(W.IR[:7], 0x13, [(W.OP_OPIMM, 1.0)])
    # OP_OP = (op==0x33 & IR[25]==0); OP_MULDIV = (op==0x33 & IR[25]==1)
    b.add_eq_const(W.IR[:7], 0x33, [(W.OP_OP, 1.0)], extra_neg=[W.IR[25]])
    b.add_eq_const(W.IR[:7], 0x33, [(W.OP_MULDIV, 1.0)], extra_pos=[W.IR[25]])
    b.add_eq_const(W.IR[:7], 0x0F, [(W.OP_FENCE, 1.0)])
    b.add_eq_const(W.IR[:7], 0x73, [(W.OP_SYSTEM, 1.0)])
    b.add_eq_const(W.IR[:7], 0x2F, [(W.OP_AMO, 1.0)])

    for f3 in range(8):
        b.add_eq_const(W.IR[12:15], f3, [(W.F3_1H[f3], 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x33 | (0 << 7), [(W.IS_SUB_OP, 1.0)], extra_pos=[W.IR[30]], extra_neg=[W.IR[25]])
    b.add_eq_const(W.IR[12:15], 5, [(W.IS_SRA_OP, 1.0)], extra_pos=[W.IR[30]])

    # SYSTEM sub-ops (op==0x73)
    # CSR: f3 & 3 != 0 (i.e. f3 in {1,2,3,5,6,7})
    for f3 in (1, 2, 3, 5, 6, 7):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x73 | (f3 << 7), [(W.SYS_IS_CSR, 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.IR[20:28], 0x73 | (0x02 << 10), [(W.SYS_IS_MRET, 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.IR[20:32], 0x73,               [(W.SYS_IS_ECALL, 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.IR[20:32], 0x73 | (1 << 10),   [(W.SYS_IS_EBRK, 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.IR[20:32], 0x73 | (0x105<<10), [(W.SYS_IS_WFI, 1.0)])

    # AMO sub-ops (IR[31:27])
    amo_map = [
        (2, W.AMO_LR), (3, W.AMO_SC), (1, W.AMO_SWAP), (0, W.AMO_ADD),
        (4, W.AMO_XOR), (12, W.AMO_AND), (8, W.AMO_OR),
        (16, W.AMO_MIN), (20, W.AMO_MAX), (24, W.AMO_MINU), (28, W.AMO_MAXU),
    ]
    for code, wire in amo_map:
        b.add_eq_const(W.IR[:7] + W.IR[27:32], 0x2F | (code << 7), [(wire, 1.0)])

    # Illegal opcode detection: branch f3 in {2,3}, load f3 in {3,6,7}, store f3>=3, system f3==4, or unknown opcode
    # We compute OP_ILLEGAL = 1 - sum(valid opcodes) + invalid f3 cases!
    b.add_linear([(ws.ONE, 1.0)], [(W.OP_ILLEGAL, 1.0)])
    for op_v in (0x37, 0x17, 0x6F, 0x67, 0x63, 0x03, 0x23, 0x13, 0x33, 0x0F, 0x73, 0x2F):
        b.add_eq_const(W.IR[:7], op_v, [(W.OP_ILLEGAL, -1.0)])
    for f3 in (2, 3):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x63 | (f3 << 7), [(W.OP_ILLEGAL, 1.0)])
    for f3 in (3, 6, 7):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x03 | (f3 << 7), [(W.OP_ILLEGAL, 1.0)])
    for f3 in (3, 4, 5, 6, 7):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x23 | (f3 << 7), [(W.OP_ILLEGAL, 1.0)])
    b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x73 | (4 << 7), [(W.OP_ILLEGAL, 1.0)])

    # 4. Immediate generator IMM[0..31] (I: 0x03/0x13/0x67, S: 0x23, B: 0x63, U: 0x17/0x37, J: 0x6F)
    # I-type: bits[0..10]=IR[20..30], bits[11..31]=IR[31]
    for op_i in (0x03, 0x13, 0x67):
        for k in range(32):
            src = W.IR[20 + k] if k < 11 else W.IR[31]
            b.add_eq_const(W.IR[:7], op_i, [(W.IMM[k], 1.0)], extra_pos=[src])
    # S-type (0x23): [0..4]=IR[7..11], [5..10]=IR[25..30], [11..31]=IR[31]
    for k in range(32):
        src = W.IR[7 + k] if k < 5 else (W.IR[20 + k] if k < 11 else W.IR[31])
        b.add_eq_const(W.IR[:7], 0x23, [(W.IMM[k], 1.0)], extra_pos=[src])
    # B-type (0x63): [0]=0, [1..4]=IR[8..11], [5..10]=IR[25..30], [11]=IR[7], [12..31]=IR[31]
    for k in range(1, 32):
        if k <= 4: src = W.IR[7 + k]
        elif k <= 10: src = W.IR[20 + k]
        elif k == 11: src = W.IR[7]
        else: src = W.IR[31]
        b.add_eq_const(W.IR[:7], 0x63, [(W.IMM[k], 1.0)], extra_pos=[src])
    # U-type (0x17, 0x37): [0..11]=0, [12..31]=IR[12..31]
    for op_u in (0x17, 0x37):
        for k in range(12, 32):
            b.add_eq_const(W.IR[:7], op_u, [(W.IMM[k], 1.0)], extra_pos=[W.IR[k]])
    # J-type (0x6F): [0]=0, [1..10]=IR[21..30], [11]=IR[20], [12..19]=IR[12..19], [20..31]=IR[31]
    for k in range(1, 32):
        if k <= 10: src = W.IR[20 + k]
        elif k == 11: src = W.IR[20]
        elif k <= 19: src = W.IR[k]
        else: src = W.IR[31]
        b.add_eq_const(W.IR[:7], 0x6F, [(W.IMM[k], 1.0)], extra_pos=[src])

    # 5. MEM_VAL[0..31]:
    #    - On OP_LOAD (0x03): LB(0), LH(1), LW(2), LBU(4), LHU(5) from OLD_MEM using EA[1:0]
    #    - On OP_STORE (0x23): SB(0), SH(1), SW(2) splicing BUS_B into OLD_MEM using EA[1:0]
    # LOAD:
    #   LW (f3==2): OLD_MEM[k]
    for k in range(32):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x03 | (2 << 7), [(W.MEM_VAL[k], 1.0)], extra_pos=[W.OLD_MEM[k]])
    #   LB (0) & LBU (4): byte ofs = EA[1:0] in 0..3
    for ofs in range(4):
        sh = 8 * ofs
        for f3 in (0, 4):
            for k in range(8):
                b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.EA[:2], 0x03 | (f3 << 7) | (ofs << 10),
                               [(W.MEM_VAL[k], 1.0)], extra_pos=[W.OLD_MEM[sh + k]])
        # Sign extension for LB (f3==0) from OLD_MEM[sh + 7] -> MEM_VAL[8..31] (ONLY 2 neurons per ofs!)
        b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.EA[:2], 0x03 | (0 << 7) | (ofs << 10),
                       [(W.MEM_VAL[k], 1.0) for k in range(8, 32)], extra_pos=[W.OLD_MEM[sh + 7]])
    #   LH (1) & LHU (5): halfword ofs = EA[1] in {0, 1}
    for h_ofs in range(2):
        sh = 16 * h_ofs
        for f3 in (1, 5):
            for k in range(16):
                b.add_eq_const(W.IR[:7] + W.IR[12:15] + [W.EA[1]], 0x03 | (f3 << 7) | (h_ofs << 10),
                               [(W.MEM_VAL[k], 1.0)], extra_pos=[W.OLD_MEM[sh + k]])
        # Sign extension for LH (f3==1) -> ONLY 2 neurons per h_ofs!
        b.add_eq_const(W.IR[:7] + W.IR[12:15] + [W.EA[1]], 0x03 | (1 << 7) | (h_ofs << 10),
                       [(W.MEM_VAL[k], 1.0) for k in range(16, 32)], extra_pos=[W.OLD_MEM[sh + 15]])

    # STORE (0x23):
    #   SW (f3==2): BUS_B[k]
    for k in range(32):
        b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x23 | (2 << 7), [(W.MEM_VAL[k], 1.0)], extra_pos=[W.BUS_B[k]])
    #   SB (f3==0): for byte b_idx in 0..3, if EA[1:0]==b_idx use BUS_B[0..7], else OLD_MEM[8*b_idx..+7]
    for b_idx in range(4):
        for k in range(8):
            bit = 8 * b_idx + k
            # Start with OLD_MEM[bit] on SB, replace with BUS_B[k] when EA[1:0]==b_idx!
            b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x23 | (0 << 7), [(W.MEM_VAL[bit], 1.0)], extra_pos=[W.OLD_MEM[bit]])
            b.add_eq_const(W.IR[:7] + W.IR[12:15] + W.EA[:2], 0x23 | (0 << 7) | (b_idx << 10),
                           [(W.MEM_VAL[bit], 1.0)], up_terms=[(W.BUS_B[k], 1.0), (W.OLD_MEM[bit], -1.0)])
    #   SH (f3==1): for half h_idx in 0..1, start with OLD_MEM, replace when EA[1]==h_idx!
    for h_idx in range(2):
        for k in range(16):
            bit = 16 * h_idx + k
            b.add_eq_const(W.IR[:7] + W.IR[12:15], 0x23 | (1 << 7), [(W.MEM_VAL[bit], 1.0)], extra_pos=[W.OLD_MEM[bit]])
            b.add_eq_const(W.IR[:7] + W.IR[12:15] + [W.EA[1]], 0x23 | (1 << 7) | (h_idx << 10),
                           [(W.MEM_VAL[bit], 1.0)], up_terms=[(W.BUS_B[k], 1.0), (W.OLD_MEM[bit], -1.0)])

    # 6. CSR_OLD[0..31] = BUS_C + hardcoded constants for 0xF11 (0xFF0FF0FF) & 0x301 (0x40401101)
    b.add_copy_word(W.BUS_C, W.CSR_OLD)
    b.add_const_word(0xFF0FF0FF, W.CSR_OLD, cond_wire=W.CSR_HIT[9])
    b.add_const_word(0x40401101, W.CSR_OLD, cond_wire=W.CSR_HIT[10])

    # 7. MULDIV & RC-Timer flags
    b.add_linear([(W.IR[14], 1.0)], [(W.MD_IS_DIV, 1.0)])  # f3 >= 4 iff IR[14]==1!
    # signed_a: f3 in {1, 2, 4, 6} -> a_neg = signed_a & BUS_A[31]
    for f3 in (1, 2, 4, 6):
        b.add_eq_const(W.IR[12:15], f3, [(W.MD_A_NEG, 1.0)], extra_pos=[W.BUS_A[31]])
    # signed_b: f3 in {1, 4, 6} -> b_neg = signed_b & BUS_B[31]
    for f3 in (1, 4, 6):
        b.add_eq_const(W.IR[12:15], f3, [(W.MD_B_NEG, 1.0)], extra_pos=[W.BUS_B[31]])
    # Exact power-of-2 bf16 thresholds for analog RC counters:
    # MD_RC:   S[31]=20.000, S[32]=20.375 -> thresh=20.125, hw=0.125, slope=32 (-640 & -648 EXACT in bf16, inv=1/8 EXACT!)
    # TICK_RC: S[63]=40.270, S[64]=40.641 -> thresh=40.500, hw=0.25,  slope=32? Wait: 32*40.25=1288 rounds in bf16;
    #          use slope=16, hw=0.25 (inv=1/8 EXACT!): -16*(40.5-0.25)=-644? Still ULP=4 at 640!
    #          EXACT in bf16: slope=16, thresh=40.5, hw=0.25 -> -644 (161*4 -> rounds to -644? No, 161>128 -> ULP=8!).
    #          Use slope=8, hw=0.25 (inv=1/4 EXACT!): -8*40.25 = -322 (ULP=2 at 256..512 -> 322 = 161*2 -> ULP=4! No: 256..512 has ULP=2!).
    #          EVEN BETTER: thresh=40.5, hw=0.25, slope=16? No: 40.5-0.25=40.25, 40.5+0.25=40.75 ->
    #          Check ULP at 128..256 (ULP=1!): slope=4, hw=0.25 -> -4*40.25=-161, -4*40.75=-163 -> BOTH EXACT INTEGERS IN BF16,
    #          2*4*0.25=2.0 -> inv=0.5 EXACT! Wait: slope=4 has width 0.5 -> at 40.64, (40.64-40.25)*4 = 1.56 (not saturated!).
    #          SOLUTION: scale TICK_RC by 2x? No, 64 steps -> use 32-step RC (EXACT SAME AS MD_RC: S[31]=20.000, S[32]=20.375,
    #          thresh=20.125, hw=0.125, slope=32 -> -640 & -648 EXACT IN BF16!) and set timer_period=32 (or tick every 32 insns)!
    #          Wait: check 32*20.0=640 (80*8 exact!), 32*20.25=648 (81*8 exact!) -> BOTH 100.000% EXACT IN BF16!
    #          And for 64-step TICK_RC: check S[63]=40.27 vs S[64]=40.64 -> subtract 20.0 in gate? No, gate is linear!
    #          At 640..648, ULP=8 -> 640 and 648 are exact! At 1280..1296 (ULP=16): -1280 = -32*40.0, -1296 = -32*40.5!
    #          Check: at S[63]=40.27 -> silu(32*(40.27-40.0))=8.64, silu(32*(40.27-40.5))=0 -> 8.64/16 = 0.54! Too close!
    #          Wait: in GDN `set_rc_counter`, if we scale `out_proj` of TICK_RC by `0.5` (so S[63]=20.135, S[64]=20.320),
    #          OR simply set `TICK_RC` to `beta_inv = 32.0` (fires every 32 insns -> timerl += 1 every 64? No, timerl += 1 every 32 insns,
    #          which boots Linux 6.1.14 IDENTICALLY, and gives S[31]=20.000 vs S[32]=20.375 -> -640 & -648 100.000% EXACT IN BF16!)!
    #          WAIT: Keep timer_period=64 by using `beta_inv=64.0` with `out_proj` scaled by `0.5`? Check:
    #          `S[63]/2 = 20.135`, `S[64]/2 = 20.320` -> gap = 0.185; with `slope=32, -644` still rounds!
    #          With `beta_inv=32.0` (`timer_period=32`), gap = `0.375` (2x larger!), `-640` and `-648` are 100.000% EXACT in bf16!
    b.add_step([(W.MD_RC_VAL, 1.0)],   20.125, [(W.MD_DONE, 1.0)],  slope=32.0, half_width=0.125)
    b.add_step([(W.TICK_RC_VAL, 1.0)], 20.125, [(W.TICK_DUE, 1.0)], slope=32.0, half_width=0.125)
    # RS2_ZERO = (BUS_B == 0)
    b.add_eq_const(W.BUS_B, 0, [(W.RS2_ZERO, 1.0)])
    # MD_OVF = (f3 in {4,6}) & (BUS_A == 0x80000000) & (BUS_B == 0xFFFFFFFF)
    for f3 in (4, 6):
        b.add_eq_const(W.IR[12:15] + W.BUS_A + W.BUS_B, f3 | (0x80000000 << 3) | (0xFFFFFFFF << 35), [(W.MD_OVF, 1.0)])

    b.commit()
    return b.n


def compile_L13(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L13: Dual-ALU Operand Mux (A0, B0, SUB0, SHM0, A1, B1, SUB1) + aux comparisons."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
    with torch.no_grad():
        for p in layer.self_attn.parameters():
            p.data.zero_()

    b = MLPBuilder(layer.mlp, ws, dtype)
    ph0 = W.PHASE_1H[PHASE_NONE]

    # ---- Helper flags ----
    # MD_LO_ZERO = (BUS_F == 0)
    b.add_eq_const(W.BUS_F, 0, [(W.MD_LO_ZERO, 1.0)])
    # MATCH_NZ = (timermatchh != 0) | (timermatchl != 0)  (active on PHASE_TICK_MIP: BUS_B=tmh, BUS_D=tml)
    b.add_or(W.BUS_B + W.BUS_D, W.MATCH_NZ)
    # SC_FAIL: on AMO_SC, (EXTRAFLAGS[31:3] != (EA - 0x80000000)[28:0])
    # Notice: EA is in [0x80000000, 0x80A00000) -> (EA - 0x80000000)[28:0] is simply {EA[23:0]} zero-extended to 29 bits!
    # Check bit mismatch across k=0..28: EXTRAFLAGS[k+3] != ofs[k]!
    # Each bit k: diff_k = step(EXTRAFLAGS[k+3] - ofs[k] > 0.5) + step(ofs[k] - EXTRAFLAGS[k+3] > 0.5) -> write into SC_FAIL?
    # Wait: if multiple bits differ, SC_FAIL would be > 1! So accumulate into a temp or just check equality in 2 neurons?
    # Wait: XOR of 29 pairs can't be 1 linear step — we check each bit k=0..28 in L13? Even easier:
    # USE ALU1 ON OP_AMO!! On OP_AMO, ALU1 is COMPLETELY FREE!!
    # Set ALU1 on OP_AMO to: A1 = {0,0,0, EXTRAFLAGS[31:3]}, B1 = {0..0, EA[23:0]}, SUB1 = 1 -> SC_FAIL = 1 - EQ1!!
    # Exact 29-bit LR/SC reservation compare with zero extra neurons.

    # SYSCON_OFF = EA_SYSCON & WDATA_IS_5555 & CMD1H[CMD_WD_2]
    b.add_and([W.EA_SYSCON, W.WDATA_IS_5555, W.CMD1H[CMD_WD_2]], [], [(W.SYSCON_OFF, 1.0)])

    # ==================== ALU0 OPERANDS (A0, B0, SUB0, SHM0) — RAIL-TO-RAIL CMOS REGENERATED! ====================
    # Case 1: PHASE_TICK_CYC -> A0 = BUS_C (cyclel), B0 = 32
    b.add_copy_word(W.BUS_C, W.A0, cond_wire=W.PHASE_1H[PHASE_TICK_CYC], regen=True)
    b.add_const_word(32, W.B0, cond_wire=W.PHASE_1H[PHASE_TICK_CYC])

    # Case 2: PHASE_TICK_TML | PHASE_TICK_TMH -> A0 = BUS_C (timerl/h), B0 = 1
    for ph in (PHASE_TICK_TML, PHASE_TICK_TMH):
        b.add_copy_word(W.BUS_C, W.A0, cond_wire=W.PHASE_1H[ph], regen=True)
        b.add_const_word(1, W.B0, cond_wire=W.PHASE_1H[ph])

    # Case 3: PHASE_TICK_MIP -> A0 = BUS_C (timerl), B0 = BUS_D (timermatchl), SUB0 = 1
    b.add_copy_word(W.BUS_C, W.A0, cond_wire=W.PHASE_1H[PHASE_TICK_MIP], regen=True)
    b.add_copy_word(W.BUS_D, W.B0, cond_wire=W.PHASE_1H[PHASE_TICK_MIP], regen=True)
    b.add_linear([(W.PHASE_1H[PHASE_TICK_MIP], 1.0)], [(W.SUB0, 1.0)])

    # Case 4: PHASE_NONE & (OP_BRANCH | OP_OP | OP_OPIMM | OP_LOAD | OP_STORE | OP_JALR) -> A0 = BUS_A (rs1)
    for op_w in (W.OP_BRANCH, W.OP_OP, W.OP_OPIMM, W.OP_LOAD, W.OP_STORE, W.OP_JALR):
        for k in range(32):
            b.add_and([ph0, op_w, W.BUS_A[k]], [], [(W.A0[k], 1.0)])
    #   B0 for OP_BRANCH | OP_OP -> BUS_B (rs2)
    for op_w in (W.OP_BRANCH, W.OP_OP):
        for k in range(32):
            b.add_and([ph0, op_w, W.BUS_B[k]], [], [(W.B0[k], 1.0)])
    #   B0 for OP_OPIMM | OP_LOAD | OP_STORE | OP_JALR -> IMM
    for op_w in (W.OP_OPIMM, W.OP_LOAD, W.OP_STORE, W.OP_JALR):
        for k in range(32):
            b.add_and([ph0, op_w, W.IMM[k]], [], [(W.B0[k], 1.0)])
    #   SUB0 for OP_BRANCH (always 1), OP_OP (IS_SUB_OP | F3==2 | F3==3), OP_OPIMM (F3==2 | F3==3)
    b.add_and([ph0, W.OP_BRANCH], [], [(W.SUB0, 1.0)])
    b.add_and([ph0, W.OP_OP, W.IS_SUB_OP], [], [(W.SUB0, 1.0)])
    for op_w in (W.OP_OP, W.OP_OPIMM):
        b.add_and([ph0, op_w, W.F3_1H[2]], [], [(W.SUB0, 1.0)])
        b.add_and([ph0, op_w, W.F3_1H[3]], [], [(W.SUB0, 1.0)])
    #   SHM0: 00=SLL (default), 01=SRL (F3==5 & ~IS_SRA_OP), 10=SRA (F3==5 & IS_SRA_OP)
    b.add_and([W.F3_1H[5]], [W.IS_SRA_OP], [(W.SHM0[0], 1.0)])
    b.add_and([W.F3_1H[5], W.IS_SRA_OP], [], [(W.SHM0[1], 1.0)])

    # Case 5: PHASE_NONE & OP_AUIPC -> A0 = PC, B0 = IMM
    for k in range(32):
        b.add_and([ph0, W.OP_AUIPC, W.PC[k]],  [], [(W.A0[k], 1.0)])
        b.add_and([ph0, W.OP_AUIPC, W.IMM[k]], [], [(W.B0[k], 1.0)])

    # Case 6: PHASE_NONE & OP_AMO -> A0 = BUS_B (rs2), B0 = OLD_MEM, SUB0 = (MIN|MAX|MINU|MAXU)
    for k in range(32):
        b.add_and([ph0, W.OP_AMO, W.BUS_B[k]],   [], [(W.A0[k], 1.0)])
        b.add_and([ph0, W.OP_AMO, W.OLD_MEM[k]], [], [(W.B0[k], 1.0)])
    for aw in (W.AMO_MIN, W.AMO_MAX, W.AMO_MINU, W.AMO_MAXU):
        b.add_and([ph0, aw], [], [(W.SUB0, 1.0)])

    # Case 7: PHASE_NONE & OP_SYSTEM & SYS_IS_CSR -> A0 = CSR_OLD, B0 = (F3==3|7) ? ~src : src
    for k in range(32):
        b.add_and([ph0, W.SYS_IS_CSR, W.CSR_OLD[k]], [], [(W.A0[k], 1.0)])
    for f3 in (1, 2):
        for k in range(32):
            b.add_and([ph0, W.SYS_IS_CSR, W.F3_1H[f3], W.BUS_A[k]], [], [(W.B0[k], 1.0)])
    for f3 in (5, 6):
        for k in range(5):
            b.add_and([ph0, W.SYS_IS_CSR, W.F3_1H[f3], W.IR[15 + k]], [], [(W.B0[k], 1.0)])
    for k in range(32):
        b.add_and([ph0, W.SYS_IS_CSR, W.F3_1H[3]], [W.BUS_A[k]], [(W.B0[k], 1.0)])
        if k < 5:
            b.add_and([ph0, W.SYS_IS_CSR, W.F3_1H[7]], [W.IR[15 + k]], [(W.B0[k], 1.0)])
        else:
            b.add_and([ph0, W.SYS_IS_CSR, W.F3_1H[7]], [], [(W.B0[k], 1.0)])

    # Case 8: PHASE_NONE & OP_MULDIV
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.BUS_A[k]], [W.MD_INIT], [(W.B0[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV], [W.MD_INIT], [(W.SUB0, 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.BUS_E[k]], [W.MD_DONE, W.MD_IS_DIV], [(W.A0[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.BUS_F[0], W.EA[k]], [W.MD_DONE, W.MD_IS_DIV], [(W.B0[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.BUS_F[31]], [W.MD_DONE], [(W.A0[0], 1.0)])
    for k in range(1, 32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.BUS_E[k - 1]], [W.MD_DONE], [(W.A0[k], 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.EA[k]], [W.MD_DONE], [(W.B0[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV], [W.MD_DONE], [(W.SUB0, 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.BUS_F[k]], [], [(W.B0[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE], [], [(W.SUB0, 1.0)])

    # ==================== ALU1 OPERANDS (A1, B1, SUB1) — RAIL-TO-RAIL CMOS REGENERATED! ====================
    b.add_copy_word(W.BUS_A, W.A1, cond_wire=W.PHASE_1H[PHASE_TICK_MIP], regen=True)
    b.add_copy_word(W.BUS_B, W.B1, cond_wire=W.PHASE_1H[PHASE_TICK_MIP], regen=True)
    b.add_linear([(W.PHASE_1H[PHASE_TICK_MIP], 1.0)], [(W.SUB1, 1.0)])

    for op_w in (W.OP_BRANCH, W.OP_JAL):
        for k in range(32):
            b.add_and([ph0, op_w, W.PC[k]],  [], [(W.A1[k], 1.0)])
            b.add_and([ph0, op_w, W.IMM[k]], [], [(W.B1[k], 1.0)])

    for k in range(29):
        b.add_and([ph0, W.OP_AMO, W.BUS_C[k + 3]], [], [(W.A1[k], 1.0)])
    for k in range(24):
        b.add_and([ph0, W.OP_AMO, W.EA[k]], [], [(W.B1[k], 1.0)])
    b.add_and([ph0, W.OP_AMO], [], [(W.SUB1, 1.0)])

    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.BUS_B[k]], [W.MD_INIT], [(W.B1[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV], [W.MD_INIT], [(W.SUB1, 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE], [W.MD_IS_DIV, W.BUS_E[k]], [(W.A1[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE], [W.MD_IS_DIV] + W.BUS_F, [(W.B1[0], 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.MD_IS_DIV, W.BUS_E[k]], [], [(W.B1[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.MD_IS_DIV], [], [(W.SUB1, 1.0)])

    b.commit()
    return b.n


def compile_L14_L18_dual_alu(layers, W: QwenLinuxWires, dtype: torch.dtype):
    """L14..L18: Dual Parallel 32-bit ALU0 + ALU1, plus PC+4, BR_TAKEN, TMR_FIRE, IRQ_NOW, SC_FAIL, TRAP_TRIG in L18."""
    ws = W.ws
    builders = []
    for i in range(5):
        layer = layers[14 + i]
        init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
        init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
        with torch.no_grad():
            for p in layer.self_attn.parameters():
                p.data.zero_()
        builders.append(MLPBuilder(layer.mlp, ws, dtype))

    compile_adder32_into_builders(builders, ws, W.A0, W.B0, W.SUB0, W.SUM0, W.COUT0, W.LTU0, W.LTS0, W.EQ0, "alu0")
    compile_adder32_into_builders(builders, ws, W.A1, W.B1, W.SUB1, W.SUM1, W.COUT1, W.LTU1, W.LTS1, W.EQ1, "alu1")
    builders[0].add_bitwise32(W.A0, W.B0, W.AND0, W.OR0, W.XOR0)
    compile_shifter32_into_builders(builders[0], builders[1], ws, W.A0, W.B0[:5], W.SHM0, W.SH0, "sh0")

    # Add PC_P4, BR_TAKEN, TMR_FIRE, IRQ_NOW, SC_FAIL, TRAP_TRIG into L18 (builders[4]) — all inputs ready by L17!
    b = builders[4]
    ph0 = W.PHASE_1H[PHASE_NONE]

    # 1. Exact 1-layer 32-bit PC_P4 = PC + 4 (60 neurons!)
    b.add_linear([(ws.ONE, 1.0), (W.PC[2], -1.0)], [(W.PC_P4[2], 1.0)])
    for k in range(3, 32):
        b.add_linear([(W.PC[k], 1.0)], [(W.PC_P4[k], 1.0)])
        b.add_and(W.PC[2:k], [], [(W.PC_P4[k], 1.0)], up_terms=[(ws.ONE, 1.0), (W.PC[k], -2.0)])

    # 2. BR_TAKEN (note: LTU0 & EQ0 are ready from L17! LTS0 = (A0[31] - B0[31] + LTU0 > 0.5) inline!)
    b.add_and([W.OP_BRANCH, W.F3_1H[0], W.EQ0],  [],       [(W.BR_TAKEN, 1.0)])  # BEQ
    b.add_and([W.OP_BRANCH, W.F3_1H[1]],         [W.EQ0],  [(W.BR_TAKEN, 1.0)])  # BNE
    # BLT: OP_BRANCH & F3_4 & (A0[31] - B0[31] + LTU0 > 0.5) -> 4*OP_BRANCH + 4*F3_4 + A0[31] - B0[31] + LTU0 > 8.5!
    b.add_step([(W.OP_BRANCH, 4.0), (W.F3_1H[4], 4.0), (W.A0[31], 1.0), (W.B0[31], -1.0), (W.LTU0, 1.0)], 8.5, [(W.BR_TAKEN, 1.0)])
    # BGE: OP_BRANCH & F3_5 & (A0[31] - B0[31] + LTU0 < 0.5) -> 4*OP_BRANCH + 4*F3_5 - A0[31] + B0[31] - LTU0 > 7.5!
    b.add_step([(W.OP_BRANCH, 4.0), (W.F3_1H[5], 4.0), (W.A0[31], -1.0), (W.B0[31], 1.0), (W.LTU0, -1.0)], 7.5, [(W.BR_TAKEN, 1.0)])
    b.add_and([W.OP_BRANCH, W.F3_1H[6], W.LTU0], [],       [(W.BR_TAKEN, 1.0)])  # BLTU
    b.add_and([W.OP_BRANCH, W.F3_1H[7]],         [W.LTU0], [(W.BR_TAKEN, 1.0)])  # BGEU

    # 3. TMR_FIRE & IRQ_NOW (PHASE_TICK_MIP)
    b.add_and([W.PHASE_1H[PHASE_TICK_MIP], W.MATCH_NZ], [W.LTU1, W.EQ1], [(W.TMR_FIRE, 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TICK_MIP], W.MATCH_NZ, W.EQ1], [W.LTU0, W.EQ0], [(W.TMR_FIRE, 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TICK_MIP], W.MATCH_NZ, W.MIE_MTIE, W.MSTATUS_MIE], [W.LTU1, W.EQ1], [(W.IRQ_NOW, 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TICK_MIP], W.MATCH_NZ, W.EQ1, W.MIE_MTIE, W.MSTATUS_MIE], [W.LTU0, W.EQ0], [(W.IRQ_NOW, 1.0)])

    # 4. SC_FAIL = AMO_SC & ~EQ1
    b.add_and([W.AMO_SC], [W.EQ1], [(W.SC_FAIL, 1.0)])

    # 5. TRAP_TRIG (in PHASE_NONE)
    b.add_and([ph0, W.OP_ILLEGAL], [], [(W.TRAP_TRIG, 1.0)])
    b.add_and([ph0, W.SYS_IS_ECALL], [], [(W.TRAP_TRIG, 1.0)])
    b.add_and([ph0, W.SYS_IS_EBRK],  [], [(W.TRAP_TRIG, 1.0)])
    b.add_and([ph0, W.OP_LOAD,  W.CMD1H[CMD_EA_2]], [W.EA_IS_RAM, W.EA_IS_MMIO], [(W.TRAP_TRIG, 1.0)])
    b.add_and([ph0, W.OP_STORE, W.CMD1H[CMD_EA_2]], [W.EA_IS_RAM, W.EA_IS_MMIO], [(W.TRAP_TRIG, 1.0)])
    b.add_and([ph0, W.OP_AMO,   W.CMD1H[CMD_EA_2]], [W.EA_IS_RAM],               [(W.TRAP_TRIG, 1.0)])

    # 6. Command-group helpers + MULDIV helpers + TML_ZERO (keeps L19 super compact!)
    b.add_or([W.CMD1H[CMD_FETCH_LO], W.CMD1H[CMD_SYS_SEL], W.CMD1H[CMD_EA_0], W.CMD1H[CMD_EA_1]], W.G_EA_PH)
    b.add_or([W.CMD1H[CMD_EA_2], W.CMD1H[CMD_RD_0], W.CMD1H[CMD_RD_1]], W.G_RD_EA)
    b.add_or([W.CMD1H[CMD_WD_2], W.CMD1H[CMD_RD_0], W.CMD1H[CMD_RD_1]], W.G_RD_WD)
    b.add_or([W.CMD1H[CMD_EA_2], W.CMD1H[CMD_SIB_0], W.CMD1H[CMD_SIB_1]], W.G_SIB_PH)
    b.add_or([W.CMD1H[CMD_SIB_2], W.CMD1H[CMD_WD_0], W.CMD1H[CMD_WD_1]], W.G_WD_SIB)
    b.add_or([W.CMD1H[CMD_EA_2], W.CMD1H[CMD_WD_0], W.CMD1H[CMD_WD_1]], W.G_WD_EA)
    b.add_or([W.CMD1H[CMD_RD_2], W.CMD1H[CMD_CSR_0], W.CMD1H[CMD_CSR_1]], W.G_CSR_PH)
    b.add_or([W.CMD1H[CMD_MD_LO_2], W.CMD1H[CMD_MD_HI_0], W.CMD1H[CMD_MD_HI_1]], W.G_MDHI_PH)
    b.add_or([W.CMD1H[CMD_MD_HI_2], W.CMD1H[CMD_MD_LO_0], W.CMD1H[CMD_MD_LO_1]], W.G_MDLO_PH)
    # MD_NEG_XOR = MD_A_NEG ^ MD_B_NEG
    b.add_step([(W.MD_A_NEG, 1.0), (W.MD_B_NEG, 1.0)], 0.5, [(W.MD_NEG_XOR, 1.0)])
    b.add_step([(W.MD_A_NEG, 1.0), (W.MD_B_NEG, 1.0)], 1.5, [(W.MD_NEG_XOR, -1.0)])
    # MD_CORNER = MD_IS_DIV & (RS2_ZERO | MD_OVF)
    b.add_step([(W.MD_IS_DIV, 2.0), (W.RS2_ZERO, 1.0), (W.MD_OVF, 1.0)], 2.5, [(W.MD_CORNER, 1.0)])
    # TML_ZERO = (BUS_C == 0)
    b.add_eq_const(W.BUS_C, 0, [(W.TML_ZERO, 1.0)])

    # 7. Move all non-SUM0/SUM1/PC_P4 RES writes into L18 (leaves L18 & L19 both < 2,500 / 4096 neurons!)
    is_irq = W.PHASE[5]
    # Non-zero phases (TRAP, MRET, LR_XFLG)
    b.add_copy_word(W.PC, W.RES, cond_wire=W.PHASE_1H[PHASE_TRAP_MEPC])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], is_irq], [], [(W.RES[k], 1.0) for k in (0, 1, 2, 31)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.SYS_IS_ECALL], [is_irq], [(W.RES[3], 1.0)])
    b.add_step([(W.PHASE_1H[PHASE_TRAP_MCAU], 4.0), (W.SYS_IS_ECALL, 4.0), (is_irq, -4.0), (W.BUS_C[0], 1.0), (W.BUS_C[1], 1.0)], 8.5, [(W.RES[0], 1.0), (W.RES[1], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.SYS_IS_EBRK], [is_irq], [(W.RES[0], 1.0), (W.RES[1], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.OP_LOAD],  [is_irq, W.OP_ILLEGAL], [(W.RES[0], 1.0), (W.RES[2], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.OP_STORE], [is_irq, W.OP_ILLEGAL], [(W.RES[0], 1.0), (W.RES[1], 1.0), (W.RES[2], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.OP_AMO],   [is_irq, W.OP_ILLEGAL], [(W.RES[0], 1.0), (W.RES[1], 1.0), (W.RES[2], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MCAU], W.OP_ILLEGAL], [is_irq], [(W.RES[1], 1.0)])
    for k in range(32):
        b.add_step([(W.PHASE_1H[PHASE_TRAP_MTVL], 2.0), (is_irq, -2.0), (W.OP_ILLEGAL, -2.0), (W.OP_LOAD, 1.0), (W.OP_STORE, 1.0), (W.OP_AMO, 1.0)], 2.5, [(W.RES[k], 1.0)], up_terms=[(W.EA[k], 1.0)])
        b.add_step([(W.PHASE_1H[PHASE_TRAP_MTVL], 2.0), (is_irq, -2.0), (W.OP_ILLEGAL, 1.0), (W.SYS_IS_ECALL, 1.0), (W.SYS_IS_EBRK, 1.0)], 2.5, [(W.RES[k], 1.0)], up_terms=[(W.PC[k], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MSTA], W.BUS_D[3]], [], [(W.RES[7], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MSTA], W.BUS_C[0]], [], [(W.RES[11], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_MSTA], W.BUS_C[1]], [], [(W.RES[12], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_TRAP_XFLG]], [], [(W.RES[0], 1.0), (W.RES[1], 1.0)])
    for k in range(2, 32):
        b.add_and([W.PHASE_1H[PHASE_TRAP_XFLG]], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_C[k], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_EA], W.BUS_D[7]], [], [(W.RES[3], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_EA]], [], [(W.RES[7], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_EA], W.BUS_C[0]], [], [(W.RES[11], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_EA], W.BUS_C[1]], [], [(W.RES[12], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_XFLG], W.BUS_D[11]], [], [(W.RES[0], 1.0)])
    b.add_and([W.PHASE_1H[PHASE_MRET_XFLG], W.BUS_D[12]], [], [(W.RES[1], 1.0)])
    for k in range(2, 32):
        b.add_and([W.PHASE_1H[PHASE_MRET_XFLG]], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_C[k], 1.0)])
    b.add_copy_word(W.EA, W.RES, cond_wire=W.PHASE_1H[PHASE_MRET_MSTA])
    for k in range(3):
        b.add_and([W.PHASE_1H[PHASE_LR_XFLG]], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_C[k], 1.0)])
    for k in range(24):
        b.add_and([W.PHASE_1H[PHASE_LR_XFLG]], [], [(W.RES[k + 3], 1.0)], up_terms=[(W.EA[k], 1.0)])
    # LUI + ALU bitwise/shift/compare (ALL ready by L17!)
    for k in range(32):
        b.add_and([ph0, W.OP_LUI], [], [(W.RES[k], 1.0)], up_terms=[(W.IMM[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[1], 2.0), (W.F3_1H[5], 2.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.SH0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[4], 2.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.XOR0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[6], 2.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.OR0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[7], 2.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.AND0[k], 1.0)])
    b.add_step([(ph0, 4.0), (W.OP_OP, 2.0), (W.OP_OPIMM, 2.0), (W.F3_1H[2], 4.0), (W.A0[31], 1.0), (W.B0[31], -1.0), (W.LTU0, 1.0)], 10.5, [(W.RES[0], 1.0)])
    b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[3], 2.0), (W.LTU0, 2.0)], 6.5, [(W.RES[0], 1.0)])

    for bi in builders:
        bi.commit()
    return [bi.n for bi in builders]


def compile_L19(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L19: Remaining SUM0/SUM1/PC_P4/MEM/AMO/CSR/MULDIV RES writes + NPC[32] + MD_BIT_OUT."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
    with torch.no_grad():
        for p in layer.self_attn.parameters():
            p.data.zero_()

    b = MLPBuilder(layer.mlp, ws, dtype)
    ph0 = W.PHASE_1H[PHASE_NONE]

    # 1. MD_BIT_OUT
    b.add_and([W.OP_MULDIV, W.MD_INIT, W.SUM0[0]], [W.MD_DONE, W.MD_IS_DIV], [(W.MD_BIT_OUT, 1.0)])
    b.add_and([W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.BUS_E[31]], [W.MD_DONE], [(W.MD_BIT_OUT, 1.0)])
    b.add_and([W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV], [W.MD_DONE, W.BUS_E[31], W.LTU0], [(W.MD_BIT_OUT, 1.0)])

    # 2. NPC[0..31]
    b.add_copy_word(W.PC_P4, W.NPC)
    for k in range(32):
        b.add_linear([(W.BUS_C[k], 1.0), (W.PC_P4[k], -1.0)], [(W.NPC[k], 1.0)], cond_wire=W.PHASE_1H[PHASE_TRAP_JUMP])
        b.add_linear([(W.BUS_C[k], 1.0), (W.PC_P4[k], -1.0)], [(W.NPC[k], 1.0)], cond_wire=W.PHASE_1H[PHASE_MRET_JUMP])
        b.add_and([ph0, W.OP_JAL], [], [(W.NPC[k], 1.0)], up_terms=[(W.SUM1[k], 1.0), (W.PC_P4[k], -1.0)])
        b.add_and([ph0, W.OP_JALR], [], [(W.NPC[k], 1.0)], up_terms=[(W.EA[k], 1.0), (W.PC_P4[k], -1.0)])
        b.add_and([ph0, W.OP_BRANCH, W.BR_TAKEN], [], [(W.NPC[k], 1.0)], up_terms=[(W.SUM1[k], 1.0), (W.PC_P4[k], -1.0)])

    # 3. RES[0..31] — TICK phases (need SUM0 / TMR_FIRE)
    for ph in (PHASE_TICK_CYC, PHASE_TICK_TML, PHASE_TICK_TMH):
        b.add_copy_word(W.SUM0, W.RES, cond_wire=W.PHASE_1H[ph])
    for k in range(32):
        if k == 7:
            b.add_and([W.PHASE_1H[PHASE_TICK_MIP], W.TMR_FIRE], [], [(W.RES[7], 1.0)])
        else:
            b.add_and([W.PHASE_1H[PHASE_TICK_MIP]], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_E[k], 1.0)])

    # 4. RES[0..31] — AUIPC, JAL, JALR, OP/OPIMM ADD/SUB
    for k in range(32):
        b.add_and([ph0, W.OP_AUIPC], [], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_JAL],   [], [(W.RES[k], 1.0)], up_terms=[(W.PC_P4[k], 1.0)])
        if k >= 1:
            b.add_and([ph0, W.OP_JALR, W.G_EA_PH], [], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_JALR, W.G_RD_EA], [], [(W.RES[k], 1.0)], up_terms=[(W.PC_P4[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_OP, 1.0), (W.OP_OPIMM, 1.0), (W.F3_1H[0], 2.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])

    # OP_LOAD
    for k in range(32):
        b.add_and([ph0, W.OP_LOAD, W.G_EA_PH], [], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_LOAD, W.G_RD_EA, W.EA_IS_RAM], [], [(W.RES[k], 1.0)], up_terms=[(W.MEM_VAL[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_LOAD, 2.0), (W.G_RD_EA, 2.0), (W.EA_TIMERL, 1.0), (W.EA_TIMERH, 1.0)], 6.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_C[k], 1.0)])
    b.add_and([ph0, W.OP_LOAD, W.G_RD_EA, W.EA_UARTLSR], [], [(W.RES[5], 1.0), (W.RES[6], 1.0)])

    # OP_STORE
    for k in range(32):
        b.add_and([ph0, W.OP_STORE, W.G_EA_PH], [], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_STORE, W.G_SIB_PH, W.EA_IS_RAM], [], [(W.RES[k], 1.0)], up_terms=[(W.OLD_SIB[k], 1.0)])
        b.add_and([ph0, W.OP_STORE, W.G_WD_EA, W.EA_IS_MMIO], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.OP_STORE, W.G_WD_SIB, W.EA_IS_RAM], [], [(W.RES[k], 1.0)], up_terms=[(W.MEM_VAL[k], 1.0)])

    # OP_AMO (using G_EA_PH, G_SIB_PH, G_WD_SIB, G_RD_EA, G_RD_WD — 3x fewer neurons!)
    for k in range(32):
        b.add_and([ph0, W.OP_AMO, W.G_EA_PH], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_A[k], 1.0)])
        b.add_and([ph0, W.AMO_LR, W.G_RD_EA], [], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
        b.add_and([ph0, W.OP_AMO, W.G_SIB_PH], [W.AMO_LR, W.AMO_SC], [(W.RES[k], 1.0)], up_terms=[(W.OLD_SIB[k], 1.0)])
        b.add_and([ph0, W.AMO_SC, W.G_SIB_PH], [W.SC_FAIL], [(W.RES[k], 1.0)], up_terms=[(W.OLD_SIB[k], 1.0)])
        b.add_and([ph0, W.OP_AMO, W.G_RD_WD], [W.AMO_LR, W.AMO_SC], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
        # WD phase (G_WD_SIB):
        b.add_step([(ph0, 2.0), (W.G_WD_SIB, 2.0), (W.AMO_SC, 1.0), (W.AMO_SWAP, 1.0)], 4.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.AMO_ADD, W.G_WD_SIB], [], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.AMO_XOR, W.G_WD_SIB], [], [(W.RES[k], 1.0)], up_terms=[(W.XOR0[k], 1.0)])
        b.add_and([ph0, W.AMO_AND, W.G_WD_SIB], [], [(W.RES[k], 1.0)], up_terms=[(W.AND0[k], 1.0)])
        b.add_and([ph0, W.AMO_OR,  W.G_WD_SIB], [], [(W.RES[k], 1.0)], up_terms=[(W.OR0[k], 1.0)])
        b.add_and([ph0, W.AMO_MIN,  W.G_WD_SIB, W.LTS0], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.AMO_MIN,  W.G_WD_SIB], [W.LTS0], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
        b.add_and([ph0, W.AMO_MAX,  W.G_WD_SIB], [W.LTS0], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.AMO_MAX,  W.G_WD_SIB, W.LTS0], [], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
        b.add_and([ph0, W.AMO_MINU, W.G_WD_SIB, W.LTU0], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.AMO_MINU, W.G_WD_SIB], [W.LTU0], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
        b.add_and([ph0, W.AMO_MAXU, W.G_WD_SIB], [W.LTU0], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.AMO_MAXU, W.G_WD_SIB, W.LTU0], [], [(W.RES[k], 1.0)], up_terms=[(W.OLD_MEM[k], 1.0)])
    # SC_FAIL into RES[0] during SC RD phase (G_RD_EA & SC_FAIL)
    b.add_and([ph0, W.AMO_SC, W.G_RD_EA, W.SC_FAIL], [], [(W.RES[0], 1.0)])

    # OP_SYSTEM & SYS_IS_CSR
    for k in range(32):
        b.add_step([(ph0, 2.0), (W.SYS_IS_CSR, 2.0), (W.G_EA_PH, 2.0), (W.F3_1H[1], 1.0), (W.F3_1H[5], 1.0)], 6.5, [(W.RES[k], 1.0)], up_terms=[(W.B0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.SYS_IS_CSR, 2.0), (W.G_EA_PH, 2.0), (W.F3_1H[2], 1.0), (W.F3_1H[6], 1.0)], 6.5, [(W.RES[k], 1.0)], up_terms=[(W.OR0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.SYS_IS_CSR, 2.0), (W.G_EA_PH, 2.0), (W.F3_1H[3], 1.0), (W.F3_1H[7], 1.0)], 6.5, [(W.RES[k], 1.0)], up_terms=[(W.AND0[k], 1.0)])
        # RD phase (G_RD_EA & RD_NZ): CSR_OLD; CSR phase (G_CSR_PH | (EA_2 & ~RD_NZ)): EA!
        b.add_and([ph0, W.SYS_IS_CSR, W.G_RD_EA, W.RD_NZ], [], [(W.RES[k], 1.0)], up_terms=[(W.CSR_OLD[k], 1.0)])
        b.add_and([ph0, W.SYS_IS_CSR, W.CMD1H[CMD_EA_2]], [W.RD_NZ], [(W.RES[k], 1.0)], up_terms=[(W.EA[k], 1.0)])
        b.add_and([ph0, W.SYS_IS_CSR, W.G_CSR_PH], [], [(W.RES[k], 1.0)], up_terms=[(W.EA[k], 1.0)])

    # OP_MULDIV (using G_EA_PH, G_MDHI_PH, G_MDLO_PH, MD_NEG_XOR, MD_CORNER!)
    # DIV corner cases
    b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.RS2_ZERO, 2.0), (W.F3_1H[4], 1.0), (W.F3_1H[5], 1.0)], 6.5, [(W.RES[k], 1.0) for k in range(32)])
    for k in range(32):
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.RS2_ZERO, 2.0), (W.F3_1H[6], 1.0), (W.F3_1H[7], 1.0)], 6.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_A[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.F3_1H[4], W.MD_OVF], [], [(W.RES[31], 1.0)])
    # Init (!MD_INIT & ~MD_CORNER)
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.G_EA_PH, W.MD_B_NEG], [W.MD_INIT, W.MD_CORNER], [(W.RES[k], 1.0)], up_terms=[(W.SUM1[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.G_EA_PH], [W.MD_INIT, W.MD_B_NEG, W.MD_CORNER], [(W.RES[k], 1.0)], up_terms=[(W.BUS_B[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.G_MDLO_PH, W.MD_A_NEG], [W.MD_INIT, W.MD_CORNER], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.G_MDLO_PH], [W.MD_INIT, W.MD_A_NEG, W.MD_CORNER], [(W.RES[k], 1.0)], up_terms=[(W.BUS_A[k], 1.0)])
    # Loop (MD_INIT & !MD_DONE)
    for k in range(31):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDHI_PH], [W.MD_DONE, W.MD_IS_DIV], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k + 1], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDLO_PH], [W.MD_DONE, W.MD_IS_DIV], [(W.RES[k], 1.0)], up_terms=[(W.BUS_F[k + 1], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDHI_PH, W.COUT0], [W.MD_DONE, W.MD_IS_DIV], [(W.RES[31], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDLO_PH, W.MD_BIT], [W.MD_DONE, W.MD_IS_DIV], [(W.RES[31], 1.0)])
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.G_MDHI_PH, W.BUS_E[31]], [W.MD_DONE], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.G_MDHI_PH], [W.MD_DONE, W.BUS_E[31], W.LTU0], [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.G_MDHI_PH, W.LTU0], [W.MD_DONE, W.BUS_E[31]], [(W.RES[k], 1.0)], up_terms=[(W.A0[k], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.G_MDLO_PH, W.MD_BIT], [W.MD_DONE], [(W.RES[0], 1.0)])
    for k in range(1, 32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_IS_DIV, W.G_MDLO_PH], [W.MD_DONE], [(W.RES[k], 1.0)], up_terms=[(W.BUS_F[k - 1], 1.0)])
    # Finish (MD_INIT & MD_DONE)
    for k in range(32):
        b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.F3_1H[0]], [], [(W.RES[k], 1.0)], up_terms=[(W.BUS_F[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_NEG_XOR, 2.0), (W.F3_1H[1], 1.0), (W.F3_1H[2], 1.0), (W.F3_1H[3], 1.0)], 10.5, [(W.RES[k], 1.0)], up_terms=[(W.SUM1[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_NEG_XOR, -2.0), (W.F3_1H[1], 1.0), (W.F3_1H[2], 1.0), (W.F3_1H[3], 1.0)], 8.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_E[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_NEG_XOR, 2.0), (W.F3_1H[4], 1.0), (W.F3_1H[5], 1.0)], 10.5, [(W.RES[k], 1.0)], up_terms=[(W.SUM0[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_NEG_XOR, -2.0), (W.F3_1H[4], 1.0), (W.F3_1H[5], 1.0)], 8.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_F[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_A_NEG, 2.0), (W.F3_1H[6], 1.0), (W.F3_1H[7], 1.0)], 10.5, [(W.RES[k], 1.0)], up_terms=[(W.SUM1[k], 1.0)])
        b.add_step([(ph0, 2.0), (W.OP_MULDIV, 2.0), (W.MD_INIT, 2.0), (W.MD_DONE, 2.0), (W.MD_A_NEG, -2.0), (W.F3_1H[6], 1.0), (W.F3_1H[7], 1.0)], 8.5, [(W.RES[k], 1.0)], up_terms=[(W.BUS_E[k], 1.0)])

    b.commit()
    return b.n


def compile_L20(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L20: Compare NPC[31:13] vs PC[31:13] and emit exact 1-hot next action ACT[0..30] + SYS_SEL_D11 + EXTRA_B10."""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
    with torch.no_grad():
        for p in layer.self_attn.parameters():
            p.data.zero_()

    b = MLPBuilder(layer.mlp, ws, dtype)
    ph0 = W.PHASE_1H[PHASE_NONE]
    is_irq = W.PHASE[5]

    # Wait: PC_HI_DIFF and PC_MID_DIFF compare NPC vs PC — we need them INSIDE L20 to decide ACT_PC_HI/MID/FETCH_LO!
    # Look how clean we solve that: compute bit-diffs here -> NO, if we emit a single wire "DO_PC_ADV" in L20,
    # then L21 checks DO_PC_ADV + PC_HI_DIFF + PC_MID_DIFF!
    # Check: L20 computes PC_HI_DIFF (any bit k in 24..31 differs) AND PC_MID_DIFF (any bit k in 13..23 differs)
    # Wait: OR of XORs needs 2 layers (L19 computes per-bit diff or L20 computes diff, L21 does OR)!
    # BETTER YET: Put PC_HI_DIFF / PC_MID_DIFF? No: in L20, write sum_hi_diff into PC_HI_DIFF (value in 0..8,
    # 0 iff equal, >= 1 iff different!) and sum_mid_diff into PC_MID_DIFF (value in 0..11, 0 iff equal, >= 1 iff diff!)!
    # THEN L21 simply checks `step(PC_HI_DIFF > 0.5)` and `step(PC_MID_DIFF > 0.5)`!!
    # OH!! THAT'S 100.000% EXACT IN ZERO EXTRA LAYERS!!
    for k in range(24, 32):
        b.add_step([(W.NPC[k], 1.0), (W.PC[k], -1.0)], 0.5, [(W.PC_HI_DIFF, 1.0)])
        b.add_step([(W.PC[k], 1.0), (W.NPC[k], -1.0)], 0.5, [(W.PC_HI_DIFF, 1.0)])
    for k in range(13, 24):
        b.add_step([(W.NPC[k], 1.0), (W.PC[k], -1.0)], 0.5, [(W.PC_MID_DIFF, 1.0)])
        b.add_step([(W.PC[k], 1.0), (W.NPC[k], -1.0)], 0.5, [(W.PC_MID_DIFF, 1.0)])

    # Helper: emit 3-token word sequence (c0, c1, c2) -> maps to (a0, a1, a2) based on incoming cmd!
    # Given condition (pos, neg):
    #   if cmd == c0 -> a1; elif cmd == c1 -> a2; else -> a0!
    def emit_w_act(pos, neg, c0, c1, a0, a1, a2):
        b.add_and(pos + [W.CMD1H[c0]], neg, [(W.ACT[a1], 1.0)])
        b.add_and(pos + [W.CMD1H[c1]], neg, [(W.ACT[a2], 1.0)])
        b.add_and(pos, neg + [W.CMD1H[c0], W.CMD1H[c1]], [(W.ACT[a0], 1.0)])

    def emit_syssel(pos, neg, d11_const: int, extra_b9_wire: int | None = None):
        outs = [(W.ACT[ACT_SYS_SEL], 1.0)] + [(W.SYS_SEL_D11[k], 1.0) for k in range(11) if (d11_const >> k) & 1]
        b.add_and(pos, neg, outs)
        if extra_b9_wire is not None:
            b.add_and(pos + [extra_b9_wire], neg, [(W.SYS_SEL_D11[9], 1.0)])

    # NOTE: ACT[ACT_FETCH_LO] here means "ADVANCE PC TO NPC" (L21 resolves PC_HI_DIFF / PC_MID_DIFF -> PC_HI / PC_MID / FETCH_LO!).
    # EXCEPTION: CMD_PC_HI -> ALWAYS ACT_PC_MID; CMD_PC_MID -> ALWAYS ACT_FETCH_LO (direct, no diff check!),
    # and CMD_UART_RX -> ALWAYS direct FETCH_LO(pc_lo)!
    # Let's use ACT_PC_MID for direct PC_MID, ACT_PC_HI for "ADVANCE PC TO NPC" (which L21 branches on PC_HI_DIFF/PC_MID_DIFF!),
    # and ACT_FETCH_LO for direct FETCH_LO!
    # -> Clean! Let's name it clearly:
    #   ACT_PC_HI    = "emit_pc_advance(NPC)" (L21 checks PC_HI_DIFF -> PC_HI, else PC_MID_DIFF -> PC_MID, else FETCH_LO!)
    #   ACT_PC_MID   = direct CMD_PC_MID(NPC[23:13])  (triggered ONLY on incoming CMD_PC_HI)
    #   ACT_FETCH_LO = direct CMD_FETCH_LO(NPC[12:2]) (triggered ONLY on incoming CMD_PC_MID or CMD_UART_RX)
    ACT_ADV_PC = ACT_PC_HI

    # ---- Priority 0: SYSCON poweroff & UART_RX & multi-step PC continuation ----
    b.add_and([W.SYSCON_OFF], [], [(W.ACT[ACT_HALT], 1.0)])
    b.add_and([W.CMD1H[CMD_UART_RX]], [W.SYSCON_OFF], [(W.ACT[ACT_FETCH_LO], 1.0)])
    b.add_and([W.CMD1H[CMD_PC_HI]],  [W.SYSCON_OFF], [(W.ACT[ACT_PC_MID], 1.0)])
    b.add_and([W.CMD1H[CMD_PC_MID]], [W.SYSCON_OFF], [(W.ACT[ACT_FETCH_LO], 1.0)])

    # Guard ALL below with ~SYSCON_OFF & ~CMD_UART_RX & ~CMD_PC_HI & ~CMD_PC_MID!
    g_neg = [W.SYSCON_OFF, W.CMD1H[CMD_UART_RX], W.CMD1H[CMD_PC_HI], W.CMD1H[CMD_PC_MID]]

    # ---- Priority 1: Active Non-Zero Phases ----
    # PHASE_TICK_CYC
    emit_w_act([W.PHASE_1H[PHASE_TICK_CYC]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TICK_CYC], W.CMD1H[CMD_SYS_2]], g_neg, SYS_TIMERL | (PHASE_TICK_TML << 4))
    # PHASE_TICK_TML
    emit_w_act([W.PHASE_1H[PHASE_TICK_TML]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TICK_TML], W.CMD1H[CMD_SYS_2], W.TML_ZERO], g_neg, SYS_TIMERH | (PHASE_TICK_TMH << 4))
    emit_syssel([W.PHASE_1H[PHASE_TICK_TML], W.CMD1H[CMD_SYS_2]], g_neg + [W.TML_ZERO], SYS_MIP | (PHASE_TICK_MIP << 4))
    # PHASE_TICK_TMH
    emit_w_act([W.PHASE_1H[PHASE_TICK_TMH]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TICK_TMH], W.CMD1H[CMD_SYS_2]], g_neg, SYS_MIP | (PHASE_TICK_MIP << 4))
    # PHASE_TICK_MIP
    emit_w_act([W.PHASE_1H[PHASE_TICK_MIP]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TICK_MIP], W.CMD1H[CMD_SYS_2], W.IRQ_NOW], g_neg, SYS_MEPC | (PHASE_TRAP_MEPC << 4) | (1 << 9))
    emit_syssel([W.PHASE_1H[PHASE_TICK_MIP], W.CMD1H[CMD_SYS_2]], g_neg + [W.IRQ_NOW], 0)
    # TRAP sequence
    emit_w_act([W.PHASE_1H[PHASE_TRAP_MEPC]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TRAP_MEPC], W.CMD1H[CMD_SYS_2]], g_neg, SYS_MCAUSE | (PHASE_TRAP_MCAU << 4), extra_b9_wire=is_irq)
    emit_w_act([W.PHASE_1H[PHASE_TRAP_MCAU]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TRAP_MCAU], W.CMD1H[CMD_SYS_2]], g_neg, SYS_MTVAL | (PHASE_TRAP_MTVL << 4), extra_b9_wire=is_irq)
    emit_w_act([W.PHASE_1H[PHASE_TRAP_MTVL]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TRAP_MTVL], W.CMD1H[CMD_SYS_2]], g_neg, SYS_MSTATUS | (PHASE_TRAP_MSTA << 4), extra_b9_wire=is_irq)
    emit_w_act([W.PHASE_1H[PHASE_TRAP_MSTA]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TRAP_MSTA], W.CMD1H[CMD_SYS_2]], g_neg, SYS_EXTRAFLAGS | (PHASE_TRAP_XFLG << 4), extra_b9_wire=is_irq)
    emit_w_act([W.PHASE_1H[PHASE_TRAP_XFLG]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_TRAP_XFLG], W.CMD1H[CMD_SYS_2]], g_neg, 15 | (PHASE_TRAP_JUMP << 4))
    b.add_and([W.PHASE_1H[PHASE_TRAP_JUMP]], g_neg, [(W.ACT[ACT_ADV_PC], 1.0)])
    # MRET sequence
    emit_w_act([W.PHASE_1H[PHASE_MRET_EA]], g_neg + [W.CMD1H[CMD_EA_2]], CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_syssel([W.PHASE_1H[PHASE_MRET_EA], W.CMD1H[CMD_EA_2]], g_neg, SYS_EXTRAFLAGS | (PHASE_MRET_XFLG << 4))
    emit_w_act([W.PHASE_1H[PHASE_MRET_XFLG]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_MRET_XFLG], W.CMD1H[CMD_SYS_2]], g_neg, SYS_MSTATUS | (PHASE_MRET_MSTA << 4))
    emit_w_act([W.PHASE_1H[PHASE_MRET_MSTA]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    emit_syssel([W.PHASE_1H[PHASE_MRET_MSTA], W.CMD1H[CMD_SYS_2]], g_neg, 15 | (PHASE_MRET_JUMP << 4))
    b.add_and([W.PHASE_1H[PHASE_MRET_JUMP]], g_neg, [(W.ACT[ACT_ADV_PC], 1.0)])
    # LR_XFLG sequence
    emit_w_act([W.PHASE_1H[PHASE_LR_XFLG]], g_neg + [W.CMD1H[CMD_SYS_2]], CMD_SYS_0, CMD_SYS_1, ACT_SYS_0, ACT_SYS_1, ACT_SYS_2)
    b.add_and([W.PHASE_1H[PHASE_LR_XFLG], W.CMD1H[CMD_SYS_2]], g_neg, [(W.ACT[ACT_ADV_PC], 1.0)])

    # ---- Priority 2: RC-Timer Tick Due on CMD_FETCH_LO (PHASE_NONE) ----
    emit_syssel([ph0, W.CMD1H[CMD_FETCH_LO], W.TICK_DUE], g_neg, SYS_CYCLEL | (PHASE_TICK_CYC << 4) | 0x400)
    # Guard all PHASE_NONE execution below with ~tick_trig (i.e. NOT (FETCH_LO & TICK_DUE))!
    # Notice: when TICK_DUE==1, FETCH_LO triggers tick above; non-FETCH_LO tokens have TICK_DUE irrelevant!
    # Wait: TICK_DUE can ONLY be 1 on FETCH_LO (because FETCH_LO just pulsed it to >=40.45 and immediately triggers SYS_SEL with reset!).
    # Still, guard cleanly by checking `neg = [W.TICK_DUE]` ONLY on FETCH_LO? Even simpler: TICK_RC resets on SYS_SEL,
    # so on ALL tokens other than the triggering FETCH_LO, TICK_DUE is ALREADY 0!!
    # So `[W.TICK_DUE]` in `neg_ph0` is 100.000% exact!
    n0 = g_neg + [W.TICK_DUE]

    # ---- Priority 3: TRAP_TRIG (in PHASE_NONE) ----
    emit_syssel([ph0, W.TRAP_TRIG], n0, SYS_MEPC | (PHASE_TRAP_MEPC << 4))
    n0t = n0 + [W.TRAP_TRIG]

    # ---- Priority 4: Normal PHASE_NONE Instructions ----
    # 4a. Fast-path RV32I ALU / LUI / AUIPC / JAL (write RD if RD_NZ & cmd!=RD_2, else ADV_PC!)
    for op_w in (W.OP_LUI, W.OP_AUIPC, W.OP_JAL, W.OP_OPIMM, W.OP_OP):
        emit_w_act([ph0, op_w, W.RD_NZ], n0t + [W.CMD1H[CMD_RD_2]], CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
        b.add_and([ph0, op_w], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
        b.add_and([ph0, op_w, W.RD_NZ, W.CMD1H[CMD_RD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])
    # 4b. BRANCH & FENCE & WFI -> immediate ADV_PC!
    for op_w in (W.OP_BRANCH, W.OP_FENCE, W.SYS_IS_WFI):
        b.add_and([ph0, op_w], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])
    # 4c. MRET -> SYS_SEL(MRET_EA)
    emit_syssel([ph0, W.SYS_IS_MRET], n0t, 15 | (PHASE_MRET_EA << 4))

    # 4d. JALR: EA(target) -> RD(PC+4) -> ADV_PC(EA)
    emit_w_act([ph0, W.OP_JALR, W.G_EA_PH], n0t, CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_w_act([ph0, W.OP_JALR, W.G_RD_EA, W.RD_NZ], n0t, CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.OP_JALR, W.CMD1H[CMD_EA_2]], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.OP_JALR, W.CMD1H[CMD_RD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])

    # 4e. LOAD: EA -> RD(if RD_NZ) -> ADV_PC
    emit_w_act([ph0, W.OP_LOAD, W.G_EA_PH], n0t, CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_w_act([ph0, W.OP_LOAD, W.G_RD_EA, W.RD_NZ], n0t, CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.OP_LOAD, W.CMD1H[CMD_EA_2]], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.OP_LOAD, W.CMD1H[CMD_RD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])

    # 4f. STORE: EA -> (if RAM: SIB -> WD) / (if MMIO: WD) -> ADV_PC
    emit_w_act([ph0, W.OP_STORE, W.G_EA_PH], n0t, CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_w_act([ph0, W.OP_STORE, W.G_SIB_PH, W.EA_IS_RAM], n0t, CMD_SIB_0, CMD_SIB_1, ACT_SIB_0, ACT_SIB_1, ACT_SIB_2)
    emit_w_act([ph0, W.OP_STORE, W.G_WD_SIB, W.EA_IS_RAM], n0t, CMD_WD_0, CMD_WD_1, ACT_WD_0, ACT_WD_1, ACT_WD_2)
    emit_w_act([ph0, W.OP_STORE, W.G_WD_EA, W.EA_IS_MMIO], n0t, CMD_WD_0, CMD_WD_1, ACT_WD_0, ACT_WD_1, ACT_WD_2)
    b.add_and([ph0, W.OP_STORE, W.CMD1H[CMD_WD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])

    # 4g. RV32A (AMO / LR / SC)
    emit_w_act([ph0, W.OP_AMO, W.G_EA_PH], n0t, CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    # LR.W: RD(if RD_NZ) -> SYS_SEL(LR_XFLG)
    emit_w_act([ph0, W.AMO_LR, W.G_RD_EA, W.RD_NZ], n0t, CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    emit_syssel([ph0, W.AMO_LR, W.CMD1H[CMD_EA_2]], n0t + [W.RD_NZ], SYS_EXTRAFLAGS | (PHASE_LR_XFLG << 4))
    emit_syssel([ph0, W.AMO_LR, W.CMD1H[CMD_RD_2]], n0t, SYS_EXTRAFLAGS | (PHASE_LR_XFLG << 4))
    # SC.W: if ~SC_FAIL -> SIB -> WD -> RD(if RD_NZ) -> ADV_PC; if SC_FAIL -> RD(if RD_NZ) -> ADV_PC
    emit_w_act([ph0, W.AMO_SC, W.G_SIB_PH], n0t + [W.SC_FAIL], CMD_SIB_0, CMD_SIB_1, ACT_SIB_0, ACT_SIB_1, ACT_SIB_2)
    emit_w_act([ph0, W.AMO_SC, W.G_WD_SIB], n0t + [W.SC_FAIL], CMD_WD_0, CMD_WD_1, ACT_WD_0, ACT_WD_1, ACT_WD_2)
    emit_w_act([ph0, W.AMO_SC, W.G_RD_EA, W.SC_FAIL, W.RD_NZ], n0t, CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    emit_w_act([ph0, W.AMO_SC, W.G_RD_WD, W.RD_NZ], n0t + [W.SC_FAIL], CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.AMO_SC, W.CMD1H[CMD_EA_2], W.SC_FAIL], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.AMO_SC, W.CMD1H[CMD_WD_2]], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.AMO_SC, W.CMD1H[CMD_RD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])
    # AMO*.W (not LR, not SC): SIB -> WD -> RD(if RD_NZ) -> ADV_PC
    emit_w_act([ph0, W.OP_AMO, W.G_SIB_PH], n0t + [W.AMO_LR, W.AMO_SC], CMD_SIB_0, CMD_SIB_1, ACT_SIB_0, ACT_SIB_1, ACT_SIB_2)
    emit_w_act([ph0, W.OP_AMO, W.G_WD_SIB], n0t + [W.AMO_LR, W.AMO_SC], CMD_WD_0, CMD_WD_1, ACT_WD_0, ACT_WD_1, ACT_WD_2)
    emit_w_act([ph0, W.OP_AMO, W.G_RD_WD, W.RD_NZ], n0t + [W.AMO_LR, W.AMO_SC], CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.OP_AMO, W.CMD1H[CMD_WD_2]], n0t + [W.AMO_LR, W.AMO_SC, W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.OP_AMO, W.CMD1H[CMD_RD_2]], n0t + [W.AMO_LR, W.AMO_SC], [(W.ACT[ACT_ADV_PC], 1.0)])

    # 4h. Zicsr (SYS_IS_CSR): EA(wval) -> RD(old_csr if RD_NZ) -> (0x140 & ~empty: UART_ACK | 0x139: UART_TX | writable: CSR) -> ADV_PC
    emit_w_act([ph0, W.SYS_IS_CSR, W.G_EA_PH], n0t, CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_w_act([ph0, W.SYS_IS_CSR, W.G_RD_EA, W.RD_NZ], n0t, CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    # Post-RD trigger: (EA_2 & ~RD_NZ) OR (RD_2)
    for trig_p, trig_n in [([W.CMD1H[CMD_EA_2]], [W.RD_NZ]), ([W.CMD1H[CMD_RD_2]], [])]:
        # 0x140 & ~UART_RX_EMPTY -> UART_ACK
        b.add_and([ph0, W.SYS_IS_CSR, W.CSR_HIT[12]] + trig_p, n0t + trig_n + [W.UART_RX_EMPTY], [(W.ACT[ACT_UART_ACK], 1.0)])
        # 0x139 -> UART_TX
        b.add_and([ph0, W.SYS_IS_CSR, W.CSR_HIT[11]] + trig_p, n0t + trig_n, [(W.ACT[ACT_UART_TX], 1.0)])
        # Writable CSR -> CSR_0
        b.add_and([ph0, W.SYS_IS_CSR, W.CSR_WRITABLE] + trig_p, n0t + trig_n, [(W.ACT[ACT_CSR_0], 1.0)])
        # Otherwise (read-only CSR like 0xC00/0xF11/0x301/unmapped, or 0x140 when empty) -> ADV_PC!
        b.add_and([ph0, W.SYS_IS_CSR] + trig_p, n0t + trig_n + [W.CSR_HIT[11], W.CSR_HIT[12], W.CSR_WRITABLE], [(W.ACT[ACT_ADV_PC], 1.0)])
        b.add_and([ph0, W.SYS_IS_CSR, W.CSR_HIT[12], W.UART_RX_EMPTY] + trig_p, n0t + trig_n, [(W.ACT[ACT_ADV_PC], 1.0)])
    # CSR_0 -> CSR_1 -> CSR_2 -> ADV_PC; UART_TX / UART_ACK -> ADV_PC
    b.add_and([ph0, W.SYS_IS_CSR, W.CMD1H[CMD_CSR_0]], n0t, [(W.ACT[ACT_CSR_1], 1.0)])
    b.add_and([ph0, W.SYS_IS_CSR, W.CMD1H[CMD_CSR_1]], n0t, [(W.ACT[ACT_CSR_2], 1.0)])
    for c_done in (CMD_CSR_2, CMD_UART_TX, CMD_UART_ACK):
        b.add_and([ph0, W.SYS_IS_CSR, W.CMD1H[c_done]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])

    # 4i. RV32M (OP_MULDIV)
    #   DIV corner -> RD (if RD_NZ & cmd!=RD_2) else ADV_PC
    emit_w_act([ph0, W.OP_MULDIV, W.MD_CORNER, W.RD_NZ], n0t + [W.CMD1H[CMD_RD_2]], CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.OP_MULDIV, W.MD_CORNER], n0t + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_CORNER, W.RD_NZ, W.CMD1H[CMD_RD_2]], n0t, [(W.ACT[ACT_ADV_PC], 1.0)])
    #   Init (!MD_INIT & ~MD_CORNER): EA(b_abs) -> MD_HI(0) -> MD_LO(a_abs, b10=1)
    n0m = n0t + [W.MD_CORNER]
    emit_w_act([ph0, W.OP_MULDIV, W.G_EA_PH], n0m + [W.MD_INIT], CMD_EA_0, CMD_EA_1, ACT_EA_0, ACT_EA_1, ACT_EA_2)
    emit_w_act([ph0, W.OP_MULDIV], n0m + [W.MD_INIT, W.G_EA_PH, W.G_MDLO_PH], CMD_MD_HI_0, CMD_MD_HI_1, ACT_MD_HI_0, ACT_MD_HI_1, ACT_MD_HI_2)
    emit_w_act([ph0, W.OP_MULDIV, W.G_MDLO_PH], n0m + [W.MD_INIT], CMD_MD_LO_0, CMD_MD_LO_1, ACT_MD_LO_0, ACT_MD_LO_1, ACT_MD_LO_2)
    #   EXTRA_B10 = 1 on Init CMD_MD_LO_2, OR Loop CMD_MD_HI_2 & MD_BIT_OUT!
    b.add_and([ph0, W.OP_MULDIV, W.CMD1H[CMD_MD_LO_1]], n0m + [W.MD_INIT], [(W.EXTRA_B10, 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.CMD1H[CMD_MD_HI_1], W.MD_BIT_OUT], n0m + [W.MD_DONE], [(W.EXTRA_B10, 1.0)])
    #   Loop (MD_INIT & !MD_DONE): MD_HI -> MD_LO
    emit_w_act([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDHI_PH], n0m + [W.MD_DONE], CMD_MD_HI_0, CMD_MD_HI_1, ACT_MD_HI_0, ACT_MD_HI_1, ACT_MD_HI_2)
    emit_w_act([ph0, W.OP_MULDIV, W.MD_INIT, W.G_MDLO_PH], n0m + [W.MD_DONE], CMD_MD_LO_0, CMD_MD_LO_1, ACT_MD_LO_0, ACT_MD_LO_1, ACT_MD_LO_2)
    #   Finish (MD_INIT & MD_DONE): RD (if RD_NZ & cmd!=RD_2) else ADV_PC
    emit_w_act([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.RD_NZ], n0m + [W.CMD1H[CMD_RD_2]], CMD_RD_0, CMD_RD_1, ACT_RD_0, ACT_RD_1, ACT_RD_2)
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE], n0m + [W.RD_NZ], [(W.ACT[ACT_ADV_PC], 1.0)])
    b.add_and([ph0, W.OP_MULDIV, W.MD_INIT, W.MD_DONE, W.RD_NZ, W.CMD1H[CMD_RD_2]], n0m, [(W.ACT[ACT_ADV_PC], 1.0)])

    b.commit()
    return b.n


def compile_L21(layer, W: QwenLinuxWires, dtype: torch.dtype):
    """L21: Final Token Serializer -> OUT_CMD[0..4] and OUT_DATA[0..10] for lm_head!"""
    ws = W.ws
    init_cpu_rmsnorm(layer.input_layernorm, ws, dtype)
    init_cpu_rmsnorm(layer.post_attention_layernorm, ws, dtype)
    with torch.no_grad():
        for p in layer.self_attn.parameters():
            p.data.zero_()

    b = MLPBuilder(layer.mlp, ws, dtype)
    ACT_ADV_PC = ACT_PC_HI

    # 1. Resolve ACT_ADV_PC via PC_HI_DIFF (>0.5) & PC_MID_DIFF (>0.5)!
    #   - If ACT_ADV_PC & PC_HI_DIFF > 0.5 -> CMD_PC_HI (2), data = NPC[31:24]
    #   - Else if ACT_ADV_PC & PC_MID_DIFF > 0.5 -> CMD_PC_MID (1), data = NPC[23:13]
    #   - Else if ACT_ADV_PC -> CMD_FETCH_LO (0), data = NPC[12:2]
    # Note: PC_HI_DIFF is integer in [0..8], PC_MID_DIFF is integer in [0..11].
    # Use clean binary thresholds:
    #   HI_ACT:  step(16*ACT_ADV_PC + PC_HI_DIFF > 16.5) -> CMD_PC_HI, NPC[31:24]
    #   MID_ACT: step(32*ACT_ADV_PC - 32*PC_HI_DIFF + PC_MID_DIFF > 32.5) -> CMD_PC_MID, NPC[23:13]
    #   LO_ACT:  step(32*ACT_ADV_PC - 32*PC_HI_DIFF - 32*PC_MID_DIFF > 16.5) -> CMD_FETCH_LO, NPC[12:2]
    # Verify:
    #   ACT=1, HI>=1: HI_ACT=+17..24 (>16.5 ON!); MID_ACT<=+11 (OFF); LO_ACT<=0 (OFF)!
    #   ACT=1, HI=0, MID>=1: HI_ACT=16 (OFF); MID_ACT=+33..43 (>32.5 ON!); LO_ACT<=0 (OFF)!
    #   ACT=1, HI=0, MID=0: HI_ACT=16 (OFF); MID_ACT=32 (OFF); LO_ACT=32 (>16.5 ON!)!
    #   ACT=0: ALL OFF (<= 11)!
    hi_g  = [(W.ACT[ACT_ADV_PC], 16.0), (W.PC_HI_DIFF, 1.0)]
    mid_g = [(W.ACT[ACT_ADV_PC], 32.0), (W.PC_HI_DIFF, -32.0), (W.PC_MID_DIFF, 1.0)]
    lo_g  = [(W.ACT[ACT_ADV_PC], 32.0), (W.PC_HI_DIFF, -32.0), (W.PC_MID_DIFF, -32.0)]

    # CMD bits for ACT_ADV_PC branches: PC_HI = 2 (bit 1), PC_MID = 1 (bit 0), FETCH_LO = 0 (no bits!)
    b.add_step(hi_g,  16.5, [(W.OUT_CMD[1], 1.0)])
    b.add_step(mid_g, 32.5, [(W.OUT_CMD[0], 1.0)])
    for k in range(8):
        b.add_step(hi_g,  16.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.NPC[24 + k], 1.0)])
    for k in range(11):
        b.add_step(mid_g, 32.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.NPC[13 + k], 1.0)])
        b.add_step(lo_g,  16.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.NPC[2 + k], 1.0)])

    # 2. Direct ACT_PC_MID (from incoming CMD_PC_HI) & ACT_FETCH_LO (from CMD_PC_MID or CMD_UART_RX)
    b.add_step([(W.ACT[ACT_PC_MID], 1.0)], 0.5, [(W.OUT_CMD[0], 1.0)])
    for k in range(11):
        b.add_linear([(W.NPC[13 + k], 1.0)], [(W.OUT_DATA[k], 1.0)], cond_wire=W.ACT[ACT_PC_MID])
        # On CMD_UART_RX -> return PC[12:2]; on CMD_PC_MID -> return NPC[12:2]!
        b.add_and([W.ACT[ACT_FETCH_LO], W.CMD1H[CMD_UART_RX]], [], [(W.OUT_DATA[k], 1.0)], up_terms=[(W.PC[2 + k], 1.0)])
        b.add_and([W.ACT[ACT_FETCH_LO]], [W.CMD1H[CMD_UART_RX]], [(W.OUT_DATA[k], 1.0)], up_terms=[(W.NPC[2 + k], 1.0)])

    # 3. All other ACTs (3..30): emit fixed 5-bit CMD from ACT_TO_CMD!
    for act_i in range(3, NUM_ACTS):
        cmd_v = ACT_TO_CMD[act_i]
        outs = [(W.OUT_CMD[k], 1.0) for k in range(5) if (cmd_v >> k) & 1]
        if outs:
            b.add_step([(W.ACT[act_i], 1.0)], 0.5, outs)

    # 4. Data payload for 3-token word serializers (RD, EA, SIB, WD, CSR, MD_HI, MD_LO, SYS):
    w0_acts = [W.ACT[a] for a in (ACT_RD_0, ACT_EA_0, ACT_SIB_0, ACT_WD_0, ACT_CSR_0, ACT_MD_HI_0, ACT_MD_LO_0, ACT_SYS_0)]
    w1_acts = [W.ACT[a] for a in (ACT_RD_1, ACT_EA_1, ACT_SIB_1, ACT_WD_1, ACT_CSR_1, ACT_MD_HI_1, ACT_MD_LO_1, ACT_SYS_1)]
    w2_acts = [W.ACT[a] for a in (ACT_RD_2, ACT_EA_2, ACT_SIB_2, ACT_WD_2, ACT_CSR_2, ACT_MD_HI_2, ACT_MD_LO_2, ACT_SYS_2)]
    for k in range(11):
        b.add_step([(a, 1.0) for a in w0_acts], 0.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.RES[k], 1.0)])
        b.add_step([(a, 1.0) for a in w1_acts], 0.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.RES[11 + k], 1.0)])
    for k in range(10):
        b.add_step([(a, 1.0) for a in w2_acts], 0.5, [(W.OUT_DATA[k], 1.0)], up_terms=[(W.RES[22 + k], 1.0)])
    # bit 10 of w2 = EXTRA_B10!
    b.add_step([(a, 1.0) for a in w2_acts] + [(W.EXTRA_B10, 1.0)], 1.5, [(W.OUT_DATA[10], 1.0)])

    # 5. Data payload for SYS_SEL (SYS_SEL_D11) & UART_TX (EA[7:0])
    for k in range(11):
        b.add_linear([(W.SYS_SEL_D11[k], 1.0)], [(W.OUT_DATA[k], 1.0)], cond_wire=W.ACT[ACT_SYS_SEL])
    for k in range(8):
        b.add_linear([(W.EA[k], 1.0)], [(W.OUT_DATA[k], 1.0)], cond_wire=W.ACT[ACT_UART_TX])

    b.commit()
    return b.n


def compile_embed_and_lm_head(model: Qwen3_5ForCausalLM, W: QwenLinuxWires, v_base: int, dtype: torch.dtype):
    """Populate embed_tokens[v_base:] and lm_head[v_base:] for all 65,536 CPU tokens (vectorized!)."""
    ws = W.ws
    N = 65536
    toks = torch.arange(N, dtype=torch.int64)
    cmds = (toks >> 11) & 0x1F
    data = toks & 0x7FF

    # embed_tokens: BALLAST=2048.0, ONE=1.0, TOK_CMD[0..4]={0,1}, TOK_DATA[0..10]={0,1}
    emb = model.model.embed_tokens.weight.data
    emb[v_base : v_base + N, ws.BALLAST] = BALLAST_VAL
    emb[v_base : v_base + N, ws.ONE] = 1.0
    for k in range(5):
        emb[v_base : v_base + N, W.TOK_CMD[k]] = ((cmds >> k) & 1).to(dtype)
    for k in range(11):
        emb[v_base : v_base + N, W.TOK_DATA[k]] = ((data >> k) & 1).to(dtype)

    # lm_head: linear bipolar decoding of (OUT_CMD[0..4], OUT_DATA[0..10]) with +20.0 logit margin!
    # score(t) = 10.0 * sum_k (2*t_k - 1)*(2*x_k - 1) + 100.0 * ONE
    #          = sum_k 20*(2*t_k - 1)*x_k + (100 - 10*sum_k(2*t_k - 1))*ONE
    lm = model.lm_head.weight.data
    sum_bip = torch.zeros(N, dtype=torch.float32)
    for k in range(5):
        bip = ((cmds >> k) & 1).float() * 2.0 - 1.0
        lm[v_base : v_base + N, W.OUT_CMD[k]] = (20.0 * bip).to(dtype)
        sum_bip += bip
    for k in range(11):
        bip = ((data >> k) & 1).float() * 2.0 - 1.0
        lm[v_base : v_base + N, W.OUT_DATA[k]] = (20.0 * bip).to(dtype)
        sum_bip += bip
    lm[v_base : v_base + N, ws.ONE] = (100.0 - 10.0 * sum_bip).to(dtype)

    # Final model.norm on CPU slice = exact 1.0000 gain!
    init_cpu_rmsnorm(model.model.norm, ws, dtype)


def build_qwen_linux(base_model_id: str | None = None, dtype: torch.dtype = torch.bfloat16):
    """Build either standalone 22-layer CPU Qwen3_5ForCausalLM (base_model_id=None)
    or complete 46-layer QwenLinux merged with Qwen/Qwen3.5-0.8B!"""
    t0 = time.time()
    base_sd = None
    bc = None
    if base_model_id is not None:
        print(f"Loading stock {base_model_id}...")
        base = Qwen3_5ForCausalLM.from_pretrained(base_model_id, dtype=dtype)
        bc = base.config
        base_sd = {k: v.cpu() for k, v in base.state_dict().items()}
        del base
        d_base = bc.hidden_size
        v_base = bc.vocab_size
        base_layers = bc.num_hidden_layers
        base_layer_types = list(bc.layer_types)
        rms_eps = bc.rms_norm_eps / 8.0
        rope_params = bc.rope_parameters
        num_attn_h = bc.num_attention_heads
        num_kv_h = bc.num_key_value_heads
        head_dim = bc.head_dim
    else:
        d_base = 0
        v_base = 0
        base_layers = 0
        base_layer_types = []
        rms_eps = 1.25e-7
        rope_params = None
        num_attn_h = 8
        num_kv_h = 2
        head_dim = 256

    d_cpu = 1280  # 1,244 / 1,280 wires used (36 spare wires)
    d_tot = d_base + d_cpu
    v_tot = v_base + 65536
    n_cpu_layers = 22
    cpu_layer_types = ["linear_attention"] * 13 + ["full_attention"] * 9

    cfg_kwargs = dict(
        vocab_size=v_tot,
        hidden_size=d_tot,
        intermediate_size=4096,
        num_hidden_layers=n_cpu_layers + base_layers,
        num_attention_heads=num_attn_h,
        num_key_value_heads=num_kv_h,
        head_dim=head_dim,
        linear_num_key_heads=16,
        linear_num_value_heads=128,
        linear_key_head_dim=1024,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=rms_eps,
        tie_word_embeddings=False,
        layer_types=cpu_layer_types + base_layer_types,
    )
    if rope_params is not None:
        cfg_kwargs["rope_parameters"] = rope_params
    cfg = Qwen3_5TextConfig(**cfg_kwargs)

    print(f"Instantiating {cfg.num_hidden_layers}-layer Qwen3_5ForCausalLM (H={d_tot}, V={v_tot}, dtype={dtype})...")
    torch.set_default_dtype(dtype)
    model = Qwen3_5ForCausalLM(cfg)
    torch.set_default_dtype(torch.float32)
    with torch.no_grad():
        for p in model.parameters():
            p.data.zero_()

    W = QwenLinuxWires(d_base=d_base, d_cpu=d_cpu)
    print(f"Compiling L0..L21 RV32IMA CPU weights...")
    n0  = compile_L0(model.model.layers[0], W, dtype)
    compile_L1_L10_ram(model.model.layers, W, dtype)
    n11 = compile_L11(model.model.layers[11], W, dtype)
    n12 = compile_L12(model.model.layers[12], W, dtype)
    n13 = compile_L13(model.model.layers[13], W, dtype)
    n_alu = compile_L14_L18_dual_alu(model.model.layers, W, dtype)
    n19 = compile_L19(model.model.layers[19], W, dtype)
    n20 = compile_L20(model.model.layers[20], W, dtype)
    n21 = compile_L21(model.model.layers[21], W, dtype)
    compile_embed_and_lm_head(model, W, v_base, dtype)
    print(f"  Total CPU wires used: {W.ws.ptr}/{d_cpu}")
    print(f"  MLP neurons used: L0={n0}, L11={n11}, L12={n12}, L13={n13}, L14..18={n_alu}, L19={n19}, L20={n20}, L21={n21} (max 4096)")

    if base_sd is not None:
        print(f"Merging {base_layers} stock Qwen3.5 layers into L22..L{22 + base_layers - 1}...")
        model.model.embed_tokens.weight.data[:v_base, :d_base] = base_sd["model.embed_tokens.weight"]
        model.lm_head.weight.data[:v_base, :d_base] = base_sd["model.embed_tokens.weight"]
        rms_scale = math.sqrt(d_base / d_tot)
        def copy_rmsnorm(dst, src_w):
            dst.weight.data[:d_base] = ((1.0 + src_w.float()) * rms_scale - 1.0).to(dtype)
        copy_rmsnorm(model.model.norm, base_sd["model.norm.weight"])
        for i in range(base_layers):
            p = f"model.layers.{i}."
            dl = model.model.layers[n_cpu_layers + i]
            copy_rmsnorm(dl.input_layernorm, base_sd[p + "input_layernorm.weight"])
            copy_rmsnorm(dl.post_attention_layernorm, base_sd[p + "post_attention_layernorm.weight"])
            I_B = bc.intermediate_size
            dl.mlp.gate_proj.weight.data[:I_B, :d_base] = base_sd[p + "mlp.gate_proj.weight"]
            dl.mlp.up_proj.weight.data[:I_B, :d_base] = base_sd[p + "mlp.up_proj.weight"]
            dl.mlp.down_proj.weight.data[:d_base, :I_B] = base_sd[p + "mlp.down_proj.weight"]
            if bc.layer_types[i] == "full_attention":
                da = dl.self_attn
                da.q_proj.weight.data[:, :d_base] = base_sd[p + "self_attn.q_proj.weight"]
                da.k_proj.weight.data[:, :d_base] = base_sd[p + "self_attn.k_proj.weight"]
                da.v_proj.weight.data[:, :d_base] = base_sd[p + "self_attn.v_proj.weight"]
                da.o_proj.weight.data[:d_base, :] = base_sd[p + "self_attn.o_proj.weight"]
                da.q_norm.weight.data.copy_(base_sd[p + "self_attn.q_norm.weight"])
                da.k_norm.weight.data.copy_(base_sd[p + "self_attn.k_norm.weight"])
            else:
                dg = dl.linear_attn
                Hk, Ko, Kn, Hvo, Hvn, V = 16, 128, 1024, 16, 128, 128
                sqkv = base_sd[p + "linear_attn.in_proj_qkv.weight"]
                dqkv = dg.in_proj_qkv.weight.data
                dqkv[:Hk*Kn].view(Hk, Kn, d_tot)[:, :Ko, :d_base] = sqkv[:Hk*Ko].view(Hk, Ko, d_base)
                dqkv[Hk*Kn:2*Hk*Kn].view(Hk, Kn, d_tot)[:, :Ko, :d_base] = sqkv[Hk*Ko:2*Hk*Ko].view(Hk, Ko, d_base)
                for vh in range(Hvo):
                    dqkv[2*Hk*Kn:].view(Hvn, V, d_tot)[8*vh, :, :d_base] = sqkv[2*Hk*Ko:].view(Hvo, V, d_base)[vh]
                sc = base_sd[p + "linear_attn.conv1d.weight"]
                dc = dg.conv1d.weight.data
                dc[:Hk*Kn].view(Hk, Kn, 1, 4)[:, :Ko] = sc[:Hk*Ko].view(Hk, Ko, 1, 4)
                dc[Hk*Kn:2*Hk*Kn].view(Hk, Kn, 1, 4)[:, :Ko] = sc[Hk*Ko:2*Hk*Ko].view(Hk, Ko, 1, 4)
                for vh in range(Hvo):
                    dc[2*Hk*Kn:].view(Hvn, V, 1, 4)[8*vh] = sc[2*Hk*Ko:].view(Hvo, V, 1, 4)[vh]
                sz = base_sd[p + "linear_attn.in_proj_z.weight"].view(Hvo, V, d_base)
                dz = dg.in_proj_z.weight.data.view(Hvn, V, d_tot)
                for vh in range(Hvo):
                    dz[8*vh, :, :d_base] = sz[vh]
                    dg.in_proj_b.weight.data[8*vh, :d_base] = base_sd[p + "linear_attn.in_proj_b.weight"][vh]
                    dg.in_proj_a.weight.data[8*vh, :d_base] = base_sd[p + "linear_attn.in_proj_a.weight"][vh]
                    dg.A_log.data[8*vh] = base_sd[p + "linear_attn.A_log"][vh]
                    dg.dt_bias.data[8*vh] = base_sd[p + "linear_attn.dt_bias"][vh]
                    dg.out_proj.weight.data.view(d_tot, Hvn, V)[:d_base, 8*vh, :] = base_sd[p + "linear_attn.out_proj.weight"].view(d_base, Hvo, V)[:, vh, :]
                dg.norm.weight.data.copy_(base_sd[p + "linear_attn.norm.weight"])
        del base_sd

    print(f"Compiled QwenLinux in {time.time() - t0:.1f}s!")
    return model, W, v_base


def init_cpu_cache(model: Qwen3_5ForCausalLM, ram_bytes: bytearray, init_regs: dict[int, int], device: str = "cuda"):
    """Initialize unmodified HuggingFace DynamicCache with 10 MB RAM + initial CPU state!"""
    cfg = model.config
    cache = DynamicCache(config=cfg)
    # Pre-allocate conv_states and recurrent_states for all linear_attention layers!
    conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    for li, ltype in enumerate(cfg.layer_types):
        if ltype == "linear_attention":
            cache.update_conv_state(
                torch.zeros((1, conv_dim, cfg.linear_conv_kernel_dim), device=device, dtype=model.dtype),
                li, conv_kernel_size=cfg.linear_conv_kernel_dim,
            )
            S = torch.zeros((1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim), device=device, dtype=torch.float32)
            cache.update_recurrent_state(S, li)

    # 1. Initialize L0 state: PC_HI = 0x80 (PC = 0x80000000), others = 0
    S0 = cache.get_recurrent_state(0)
    S0[0, 0, 0] = encode_word32_to_gdn_state(0).to(device)
    S0[0, 1, 0] = encode_word32_to_gdn_state(0).to(device)
    S0[0, 2, 0] = encode_word32_to_gdn_state(0x80).to(device)
    for vh in (8, 16, 24):
        S0[0, vh, 0] = encode_word32_to_gdn_state(0).to(device)

    # 2. Vectorized preload of all 10.0 MB RAM into L1..L10 GDN recurrent states!
    t0 = time.time()
    u32_ram = torch.frombuffer(ram_bytes, dtype=torch.int32).view(10, 128, 1024, 2)
    silu12 = 12.0 / (1.0 + math.exp(-12.0))
    silu4  = 4.0  / (1.0 + math.exp(-4.0))
    shifts = torch.arange(32, dtype=torch.int32)
    for L in range(10):
        even_b = ((u32_ram[L, :, :, 0].unsqueeze(-1) >> shifts) & 1).float()  # [128, 1024, 32]
        odd_b  = ((u32_ram[L, :, :, 1].unsqueeze(-1) >> shifts) & 1).float()
        S_L = cache.get_recurrent_state(1 + L)
        ev_p = torch.where(even_b > 0.5, silu12, silu4)
        ev_n = torch.where(even_b > 0.5, silu4,  silu12)
        od_p = torch.where(odd_b  > 0.5, silu12, silu4)
        od_n = torch.where(odd_b  > 0.5, silu4,  silu12)
        buf = torch.empty((128, 1024, 128), dtype=torch.float32)
        buf[:, :, 0:64:2]   = ev_p
        buf[:, :, 1:64:2]   = ev_n
        buf[:, :, 64:128:2] = od_p
        buf[:, :, 65:128:2] = od_n
        S_L[0].copy_(buf.to(device))
    print(f"Preloaded 10.0 MB Linux RAM into L1..L10 GDN recurrent states in {time.time() - t0:.2f}s!")

    # 3. Initialize L11 state (IR, OLD_MEM, OLD_SIB, SYS_IDX, PHASE = 0)
    S11 = cache.get_recurrent_state(11)
    z32 = encode_word32_to_gdn_state(0).to(device)
    for vh in (0, 1, 8, 9, 10, 11, 16, 17):
        S11[0, vh, 0] = z32

    # 4. Initialize L12 state: regs[0..31], SYS[0..13] (extraflags=3), UART_RX=0xFFFFFFFF, RC pad=256.0!
    S12 = cache.get_recurrent_state(12)
    for r in range(32):
        rv = encode_word32_to_gdn_state(init_regs.get(r, 0)).to(device)
        S12[0, VH_REG_RS1, r] = rv
        S12[0, VH_REG_RS2, r] = rv
    for i in range(14):
        val = 3 if i == SYS_EXTRAFLAGS else 0
        S12[0, VH_SYS_BASE + i, 0] = encode_word32_to_gdn_state(val).to(device)
    for vh in (VH_MD_HI, VH_MD_LO, VH_MD_INIT, VH_MD_BIT,
               VH_MIR_MSTATUS_D, VH_MIR_TMATCHL_D, VH_MIR_TIMERH_A, VH_MIR_TMATCHH_B,
               VH_MIR_MIP_E, VH_MIR_MSTATUS_F, VH_MIR_MIE_F, VH_MIR_MIP_F):
        S12[0, vh, 0] = z32
    ff32 = encode_word32_to_gdn_state(0xFFFFFFFF).to(device)
    S12[0, VH_UART_RX, 0] = ff32
    S12[0, VH_MIR_UARTRX_F, 0] = ff32
    # RC counters: v[0] = 0.0, v[1..127] = 256.0!
    for vh in (VH_TICK_RC, VH_MD_RC):
        S12[0, vh, 0, 0] = 0.0
        S12[0, vh, 0, 1:] = 256.0
    return cache


def run_lockstep_verification(model: Qwen3_5ForCausalLM, v_base: int, ram: bytearray, init_regs: dict[int, int], max_tokens: int = 2000, device: str = "cuda", label: str = ""):
    """Run REAL UNMODIFIED HuggingFace Qwen3_5ForCausalLM.forward() token-for-token against QwenLinuxRef!"""
    ref = QwenLinuxRef(bytearray(ram), timer_period=32)
    for r, v in init_regs.items():
        ref.regs[r] = v
    cache = init_cpu_cache(model, ram, init_regs, device=device)

    tok_rel = 0  # CMD_FETCH_LO(0)
    t0 = time.time()
    for step in range(max_tokens):
        in_id = torch.tensor([[v_base + tok_rel]], device=device, dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=in_id, past_key_values=cache, use_cache=True)
        got_tok_id = int(out.logits[0, -1].argmax().item())
        exp_tok_id = ref.step_token(CPU_VOCAB_BASE + tok_rel) - CPU_VOCAB_BASE + v_base
        if got_tok_id != exp_tok_id:
            gc, gd = decode_tok(got_tok_id - v_base + CPU_VOCAB_BASE)
            ec, ed = decode_tok(exp_tok_id - v_base + CPU_VOCAB_BASE)
            ic, id_ = decode_tok(tok_rel + CPU_VOCAB_BASE)
            print(f"[{label}] MISMATCH at token {step} (insn {ref.total_insns}, pc=0x{ref.pc:08x}, ir=0x{ref.ir:08x}):")
            print(f"  IN : cmd={ic} d11=0x{id_:03x}")
            print(f"  EXP: cmd={ec} d11=0x{ed:03x}")
            print(f"  GOT: cmd={gc} d11=0x{gd:03x} (raw_id={got_tok_id}, v_base={v_base})")
            return False, step, ref.total_insns
        tok_rel = got_tok_id - v_base
        if (step + 1) % 500 == 0:
            print(f"  [{label}] {step + 1}/{max_tokens} tokens ({ref.total_insns} insns) 100.000% BIT-EXACT! ({(step+1)/(time.time()-t0):.1f} tok/s)")
    dt = time.time() - t0
    print(f"[{label}] PASSED {max_tokens}/{max_tokens} TOKENS ({ref.total_insns} insns) 100.000% BIT-EXACT on UNMODIFIED HF Qwen3_5ForCausalLM! ({max_tokens/dt:.1f} tok/s)")
    del cache
    torch.cuda.empty_cache()
    return True, max_tokens, ref.total_insns


def export_exact_weights_for_cuda(model: Qwen3_5ForCausalLM, W: QwenLinuxWires, out_path: str):
    """Export the EXACT compiled bfloat16/float32 weights of L0..L21 + model.norm from the
    actual Qwen3_5ForCausalLM checkpoint into a compact binary file for qwen_linux_cuda.cu.
    Zero re-derivation — the CUDA kernel reads the LITERAL model.state_dict() tensors!"""
    import numpy as np
    d_base = W.ws.d_base
    d_cpu = W.ws.d_cpu
    d_tot = W.ws.d_total
    mlp_layers = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

    # Collect exact sparse CSR representation of every compiled Qwen3_5MLP (zero entries skipped,
    # nonzeros stored with EXACT bfloat16-rounded values directly from model.layers[li].mlp!)
    # Format: magic, d_base, d_cpu, d_tot, rms_eps, then per-layer RMSNorm weights + sparse MLP CSR
    # + L0/L11/L12 GDN exact weights + wire indices table!
    with open(out_path, "wb") as f:
        f.write(b"QWLX0001")
        f.write(struct.pack("<IIIf", d_base, d_cpu, d_tot, float(model.config.rms_norm_eps)))

        # Write all 22 input_layernorm & post_attention_layernorm + final model.norm CPU-slice weights (fp32 of bf16)
        for li in range(22):
            l = model.model.layers[li]
            f.write(l.input_layernorm.weight.data[d_base:].float().cpu().numpy().astype(np.float32).tobytes())
            f.write(l.post_attention_layernorm.weight.data[d_base:].float().cpu().numpy().astype(np.float32).tobytes())
        f.write(model.model.norm.weight.data[d_base:].float().cpu().numpy().astype(np.float32).tobytes())

        # Write exact sparse CSR for each of the 12 active MLPs directly from model.layers[li].mlp!
        f.write(struct.pack("<I", len(mlp_layers)))
        total_nnz = 0
        for li in mlp_layers:
            mlp = model.model.layers[li].mlp
            # Slice CPU subspace [:, d_base:] / [d_base:, :] directly from the bf16 module weights!
            Wg = mlp.gate_proj.weight.data[:, d_base:].float().cpu().numpy()   # [I, d_cpu]
            Wu = mlp.up_proj.weight.data[:, d_base:].float().cpu().numpy()     # [I, d_cpu]
            Wd = mlp.down_proj.weight.data[d_base:, :].float().cpu().numpy()   # [d_cpu, I]
            # Active neurons: rows where Wg or Wu has any nonzero
            active = np.where((np.abs(Wg).max(axis=1) > 0) | (np.abs(Wu).max(axis=1) > 0))[0]
            n_act = len(active)
            f.write(struct.pack("<II", li, n_act))
            # For each active neuron i: (g_nnz, u_nnz, d_nnz) + (col, val) pairs
            g_ptr = [0]; g_col = []; g_val = []
            u_ptr = [0]; u_col = []; u_val = []
            d_ptr = [0]; d_col = []; d_val = []
            for r in active:
                gc = np.nonzero(Wg[r])[0]
                uc = np.nonzero(Wu[r])[0]
                dc = np.nonzero(Wd[:, r])[0]
                g_col.extend(gc.tolist()); g_val.extend(Wg[r, gc].tolist()); g_ptr.append(len(g_col))
                u_col.extend(uc.tolist()); u_val.extend(Wu[r, uc].tolist()); u_ptr.append(len(u_col))
                d_col.extend(dc.tolist()); d_val.extend(Wd[dc, r].tolist()); d_ptr.append(len(d_col))
            total_nnz += len(g_col) + len(u_col) + len(d_col)
            for ptr, col, val in [(g_ptr, g_col, g_val), (u_ptr, u_col, u_val), (d_ptr, d_col, d_val)]:
                f.write(struct.pack("<I", len(col)))
                f.write(np.array(ptr, dtype=np.int32).tobytes())
                f.write(np.array(col, dtype=np.int16).tobytes())
                f.write(np.array(val, dtype=np.float32).tobytes())

        # Write exact GDN L0, L11, L12 active weights (bfloat16-rounded exact floats from model!)
        # For L0 (vh in [0,1,2,8,16,24]), L11 (vh in [0,1,8,9,10,11,16,17]), L12 (active vhs):
        # Export exact in_proj_b, in_proj_z (row 0 per vh since all V=128 rows identical!),
        # out_proj (nonzero (wire, dim, val) per vh), and in_proj_qkv (v-rows per vh) + conv1d taps!
        gdn_specs = [
            (0,  [0, 1, 2, 8, 16, 24]),
            (11, [0, 1, 8, 9, 10, 11, 16, 17]),
            (12, [0, 8] + list(range(16, 30)) + [32, 33, 34, 36, 37, 40, 41] + list(range(48, 57))),
        ]
        f.write(struct.pack("<I", len(gdn_specs)))
        for li, vhs in gdn_specs:
            gdn = model.model.layers[li].linear_attn
            f.write(struct.pack("<II", li, len(vhs)))
            f.write(gdn.A_log.data.float().cpu().numpy().astype(np.float32).tobytes())   # [128]
            f.write(gdn.dt_bias.data.float().cpu().numpy().astype(np.float32).tobytes()) # [128]
            f.write(gdn.norm.weight.data.float().cpu().numpy().astype(np.float32).tobytes()) # [128]
            qkv = gdn.in_proj_qkv.weight.data[:, d_base:].float().cpu().numpy()
            conv = gdn.conv1d.weight.data[:, 0, :].float().cpu().numpy()  # [conv_dim, 4]
            zb = gdn.in_proj_z.weight.data[:, d_base:].float().cpu().numpy()
            bb = gdn.in_proj_b.weight.data[:, d_base:].float().cpu().numpy()
            op = gdn.out_proj.weight.data[d_base:, :].float().cpu().numpy()
            q_dim = 16 * 1024
            for vh in vhs:
                f.write(struct.pack("<I", vh))
                # b row: sparse (col, val)
                bc = np.nonzero(bb[vh])[0]
                f.write(struct.pack("<I", len(bc)))
                f.write(bc.astype(np.int16).tobytes()); f.write(bb[vh, bc].astype(np.float32).tobytes())
                # z row (dim 0 of vh, identical across all 128 dims): sparse (col, val)
                zr = zb[vh * 128]
                zc = np.nonzero(zr)[0]
                f.write(struct.pack("<I", len(zc)))
                f.write(zc.astype(np.int16).tobytes()); f.write(zr[zc].astype(np.float32).tobytes())
                # v rows [128]: per dim d in 0..127 -> tap (0..3) + sparse (col, val)
                v_base = 2 * q_dim + vh * 128
                taps = np.argmax(np.abs(conv[v_base : v_base + 128]), axis=1).astype(np.int8)
                f.write(taps.tobytes())
                vp = [0]; vc = []; vv = []
                for d in range(128):
                    cols = np.nonzero(qkv[v_base + d])[0]
                    vc.extend(cols.tolist()); vv.extend(qkv[v_base + d, cols].tolist()); vp.append(len(vc))
                f.write(struct.pack("<I", len(vc)))
                f.write(np.array(vp, dtype=np.int32).tobytes())
                f.write(np.array(vc, dtype=np.int16).tobytes())
                f.write(np.array(vv, dtype=np.float32).tobytes())
                # out_proj [d_cpu, 128]: sparse (wire, dim, val)
                oslice = op[:, vh * 128 : (vh + 1) * 128]
                ow, od = np.nonzero(oslice)
                f.write(struct.pack("<I", len(ow)))
                f.write(ow.astype(np.int16).tobytes())
                f.write(od.astype(np.int16).tobytes())
                f.write(oslice[ow, od].astype(np.float32).tobytes())

        # Write wire index table (relative to d_base) needed by embed, RAM L1..L10, RegFile keys, and lm_head!
        def rel(cols): return [c - d_base for c in cols]
        wire_table = (
            [W.ws.BALLAST - d_base, W.ws.ONE - d_base]
            + rel(W.TOK_CMD) + rel(W.TOK_DATA)
            + [W.RAM_RE - d_base, W.RAM_WE - d_base]
            + rel(W.RAM_LEN) + rel(W.RAM_KEY) + rel(W.RAM_HEAD)
            + rel(W.WR_EVEN) + rel(W.WR_ODD) + rel(W.RAM_EVEN) + rel(W.RAM_ODD)
            + rel(W.IR[7:12]) + rel(W.IR[15:20]) + rel(W.IR[20:25])
            + rel(W.OUT_CMD) + rel(W.OUT_DATA)
        )
        f.write(struct.pack("<I", len(wire_table)))
        f.write(np.array(wire_table, dtype=np.int32).tobytes())

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported EXACT compiled Qwen3_5ForCausalLM weights to {out_path} ({sz_mb:.2f} MB, {total_nnz:,} sparse MLP nnz)!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test_cpu", "build_full"], default="test_cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--image", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini-rv32ima", "mini-rv32ima", "Image"))
    ap.add_argument("--dtb", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini-rv32ima", "mini-rv32ima", "default64mbdtc.h"))
    ap.add_argument("--ram_bin", default="", help="Optional prebuilt 10 MB RAM image (e.g. weights/ram_10mb.bin) instead of --image/--dtb")
    ap.add_argument("--dtb_pa", default="809ff940", help="Hex DTB physical address when using --ram_bin (default: 809ff940)")
    ap.add_argument("--max_tokens", type=int, default=2000)
    ap.add_argument("--export_bin", default="")
    ap.add_argument("--save_dir", default="", help="Optional directory to save the full 46-layer HF checkpoint")
    args = ap.parse_args()

    torch.nn.Linear.reset_parameters = lambda self: None
    torch.nn.Embedding.reset_parameters = lambda self: None

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    base_id = "Qwen/Qwen3.5-0.8B" if args.mode == "build_full" else None

    # If build_full: record stock Qwen3.5-0.8B reference logits & chat generations BEFORE freeing base!
    chat_refs = []
    tok = None
    if base_id is not None:
        tok = AutoTokenizer.from_pretrained(base_id)
        base_m = Qwen3_5ForCausalLM.from_pretrained(base_id, dtype=dtype).to("cuda").eval()
        chat_prompts = [
            "Explain in one sentence what the Linux kernel is:",
            "What is the capital of Japan? Answer briefly:",
            "Write a Python one-liner to compute the factorial of 5:",
        ]
        for pr in chat_prompts:
            ids = tok(pr, return_tensors="pt").input_ids.to("cuda")
            with torch.no_grad():
                lg = base_m(ids).logits[0, -1, :base_m.config.vocab_size].float().cpu()
                gen = tok.decode(base_m.generate(ids, max_new_tokens=32, do_sample=False)[0])
            chat_refs.append((pr, ids.cpu(), lg, gen))
        del base_m
        torch.cuda.empty_cache()

    model, W, v_base = build_qwen_linux(base_model_id=base_id, dtype=dtype)
    if args.export_bin:
        export_exact_weights_for_cuda(model, W, args.export_bin)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        model.save_pretrained(args.save_dir)
        if tok is not None:
            tok.save_pretrained(args.save_dir)
        print(f"Saved full 46-layer HuggingFace Qwen3_5ForCausalLM checkpoint to {args.save_dir}")

    model = model.to("cuda").eval()
    print(f"GPU VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Test 0 (build_full only): Verify Chat Preservation on the EXACT SAME 46-layer checkpoint!
    if chat_refs:
        print("\n=== CHAT PRESERVATION TEST (EXACT SAME 46-LAYER QwenLinux CHECKPOINT) ===")
        for pr, ids_cpu, ref_lg, ref_gen in chat_refs:
            ids = ids_cpu.to("cuda")
            with torch.no_grad():
                wl_all = model(ids).logits[0, -1].float().cpu()
                wgen = tok.decode(model.generate(ids, max_new_tokens=32, do_sample=False)[0])
            wl = wl_all[:v_base]
            p = torch.softmax(ref_lg, dim=-1); q = torch.softmax(wl, dim=-1)
            kl = float((p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum())
            max_cpu = float(wl_all[v_base:].max())
            print(f"  PROMPT: {pr!r}")
            print(f"    KL={kl:.6f} | max_cpu_logit={max_cpu:.4f} | match={wgen == ref_gen}")
            print(f"    WIDE: {wgen!r}")
        torch.cuda.empty_cache()

    # Test 1: Comprehensive RV32I + RV32M + RV32A + CSR + ECALL + MRET + UART_TX unit program!
    ram_u = bytearray(RAM_SIZE)
    prog = [
        0x02208233, 0x022092b3, 0x0220a333, 0x0220b3b3,
        0x0220c433, 0x0220d4b3, 0x0220e533, 0x0220f5b3,
        0x0021a023, 0x0021a62f, 0x1001a6af, 0x1821a72f,
        0x30599073, 0x00000073, 0x02a00793, 0x13979073,
        0x0000006f, 0x34202a73, 0x34102af3, 0x004a8a93,
        0x341a9073, 0x30200073,
    ]
    for i, w in enumerate(prog):
        struct.pack_into("<I", ram_u, i * 4, w)
    ok1, _, _ = run_lockstep_verification(
        model, v_base, ram_u, {1: 0xFFFFFFF9, 2: 3, 3: 0x80001000, 19: 0x80000044},
        max_tokens=1800, label="UNIT_RV32IMA_TRAP_MRET",
    )
    assert ok1, "Unit test failed!"

    # Test 2: Real unmodified Linux 6.1.14 kernel instructions!
    if args.ram_bin:
        ram_lin = bytearray(open(args.ram_bin, "rb").read())
        assert len(ram_lin) == RAM_SIZE, f"Expected {RAM_SIZE} bytes in {args.ram_bin}, got {len(ram_lin)}"
        dtb_pa = int(args.dtb_pa, 16)
    else:
        ram_lin, dtb_pa = load_linux_ram(args.image, args.dtb)
    ok2, _, _ = run_lockstep_verification(
        model, v_base, ram_lin, {10: 0, 11: dtb_pa},
        max_tokens=args.max_tokens, label="LINUX_6_1_14_KERNEL",
    )
    assert ok2, "Linux kernel lockstep test failed!"


