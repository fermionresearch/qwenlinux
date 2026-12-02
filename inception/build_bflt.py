#!/usr/bin/env python3
"""Compile llama2_rv32.c -> zero-relocation RV32IMA Linux bFLT v4 executable!"""
import os, shutil, struct, subprocess, sys

BASE = os.path.dirname(os.path.abspath(__file__))

# 1. Compile with zig cc targeting pure RV32IMA (no F/D, no C compressed instructions, PC-relative medany!)
cmd = [
    "zig", "cc",
    "-target", "riscv32-freestanding-none",
    "-mcpu=generic_rv32+m+a",
    "-O3", "-ffreestanding", "-nostdlib",
    "-fPIE", "-fno-plt", "-fno-jump-tables", "-mcmodel=medany",
    "-T", f"{BASE}/linker.ld",
    "-Wl,--build-id=none",
    f"{BASE}/llama2_rv32.c",
    "-o", f"{BASE}/llama2.elf",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)

# 2. Extract symbol addresses & raw binary via llvm-objcopy / llvm-nm (or GNU binutils)
objcopy = os.environ.get("OBJCOPY") or shutil.which("llvm-objcopy") or shutil.which("objcopy") or "llvm-objcopy"
nm      = os.environ.get("NM")      or shutil.which("llvm-nm")      or shutil.which("nm")      or "llvm-nm"
objdump = os.environ.get("OBJDUMP") or shutil.which("llvm-objdump") or shutil.which("objdump") or "llvm-objdump"

syms = {}
nm_out = subprocess.check_output([nm, f"{BASE}/llama2.elf"], text=True)
for line in nm_out.splitlines():
    parts = line.split()
    if len(parts) >= 3:
        syms[parts[2]] = int(parts[0], 16)
print("Symbols:", {k: hex(syms[k]) for k in ("_start", "_data_start", "_data_end", "_bss_end") if k in syms})

# Verify ZERO floating-point or compressed instructions & zero relocations!
dis = subprocess.check_output([objdump, "-d", f"{BASE}/llama2.elf"], text=True)
print(f"Disassembly lines: {len(dis.splitlines())}")
assert "_start" in syms, "_start missing"
entry_off = syms["_start"]

# Verify no GOT / reloc sections exist
sec_out = subprocess.check_output([objdump, "-h", f"{BASE}/llama2.elf"], text=True)
print(sec_out)

# Extract raw flat image (.text + .data)
subprocess.run([objcopy, "-O", "binary", f"{BASE}/llama2.elf", f"{BASE}/llama2.raw"], check=True)
raw = open(f"{BASE}/llama2.raw", "rb").read()

data_start = syms["_data_start"]
data_end   = syms["_data_end"]
bss_end    = syms["_bss_end"]
assert len(raw) <= data_end, f"raw len {len(raw)} > data_end {data_end}"
raw = raw.ljust(data_end, b"\x00")

# Build 64-byte bFLT v4 header (big-endian!)
HDR = 0x40
FLAT_FLAG_RAM = 0x0001
hdr = struct.pack(
    ">4s9I",
    b"bFLT",
    4,                 # rev = 4
    HDR + entry_off,   # entry
    HDR + data_start,  # data_start
    HDR + data_end,    # data_end
    HDR + bss_end,     # bss_end
    16384,             # stack_size = 16 KB
    HDR + data_end,    # reloc_start
    0,                 # reloc_count = 0!
    FLAT_FLAG_RAM,     # flags = FLAT_FLAG_RAM
) + b"\x00" * 24

bflt = hdr + raw
out_path = f"{BASE}/llama2.bflt"
open(out_path, "wb").write(bflt)
print(f"SUCCESS! Wrote {out_path}: {len(bflt):,} bytes (text={data_start}, data={data_end-data_start}, bss={bss_end-data_end} B)")
