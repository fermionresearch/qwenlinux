#!/usr/bin/env python3
"""Build ram_inception_10mb.bin:
  - 100% unmodified upstream Linux 6.1.14 Image at 0x80000000
  - External newc CPIO initrd (/bin/llama2, /stories260K_int.bin, /bin/l) in RAM
  - Patched FDT (DTB) with console=hvc0 rdinit=/bin/sh + linux,initrd-start/end
"""
import os
import re, struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC  = f"{ROOT}/inception"
RAM_SIZE = 10 * 1024 * 1024
RAM_BASE = 0x80000000

def make_cpio_newc(entries):
    """entries: list of (name_str, mode_int, bytes_data)"""
    out = bytearray()
    ino = 1000
    for name, mode, data in entries:
        nb = name.encode("ascii") + b"\x00"
        hdr = (
            f"070701"
            f"{ino:08x}{mode:08x}{0:08x}{0:08x}"
            f"{1:08x}{0:08x}{len(data):08x}"
            f"{0:08x}{0:08x}{0:08x}{0:08x}"
            f"{len(nb):08x}{0:08x}"
        ).encode("ascii")
        out += hdr + nb
        while len(out) & 3: out += b"\x00"
        out += data
        while len(out) & 3: out += b"\x00"
        ino += 1
    # TRAILER!!!
    tb = b"TRAILER!!!\x00"
    hdr = (
        f"070701"
        f"{0:08x}{0:08x}{0:08x}{0:08x}"
        f"{1:08x}{0:08x}{0:08x}"
        f"{0:08x}{0:08x}{0:08x}{0:08x}"
        f"{len(tb):08x}{0:08x}"
    ).encode("ascii")
    out += hdr + tb
    while len(out) & 3: out += b"\x00"
    return bytes(out)

def patch_dtb_with_initrd(dtb_bytes: bytes, cmdline: str, validram: int, initrd_start: int, initrd_end: int) -> bytes:
    """Cleanly parses FDT v17, patches bootargs + memory reg + inserts linux,initrd-start/end in /chosen."""
    magic, totalsize, off_struct, off_strings, off_mem_rsvmap, version, last_comp, boot_cpuid, size_strings, size_struct = struct.unpack_from(">10I", dtb_bytes, 0)
    assert magic == 0xD00DFEED, f"Bad DTB magic {hex(magic)}"

    rsvmap = dtb_bytes[off_mem_rsvmap:off_struct]
    sblk   = bytearray(dtb_bytes[off_struct:off_struct + size_struct])
    strs   = bytearray(dtb_bytes[off_strings:off_strings + size_strings])

    def add_str(name: str) -> int:
        nb = name.encode("ascii") + b"\x00"
        idx = strs.find(nb)
        if idx >= 0: return idx
        idx = len(strs)
        strs.extend(nb)
        return idx

    off_istart = add_str("linux,initrd-start")
    off_iend   = add_str("linux,initrd-end")

    # Walk struct block, rebuilding cleanly and injecting initrd properties inside /chosen
    new_s = bytearray()
    p = 0
    depth = 0
    cur_node = []
    injected = False
    while p < len(sblk):
        tok = struct.unpack_from(">I", sblk, p)[0]; p += 4
        if tok == 1: # FDT_BEGIN_NODE
            end = sblk.index(b"\x00", p)
            nname = sblk[p:end].decode("ascii")
            new_s += struct.pack(">I", 1) + sblk[p:end+1]
            p = (end + 1 + 3) & ~3
            while len(new_s) & 3: new_s += b"\x00"
            cur_node.append(nname)
            depth += 1
        elif tok == 2: # FDT_END_NODE
            if cur_node == ["", "chosen"] and not injected:
                # Inject linux,initrd-start and linux,initrd-end (32-bit BE!)
                new_s += struct.pack(">IIII", 3, 4, off_istart, initrd_start)
                new_s += struct.pack(">IIII", 3, 4, off_iend,   initrd_end)
                injected = True
            new_s += struct.pack(">I", 2)
            cur_node.pop()
            depth -= 1
        elif tok == 3: # FDT_PROP
            plen, nameoff = struct.unpack_from(">II", sblk, p); p += 8
            pval = sblk[p:p + plen]
            p = (p + plen + 3) & ~3
            send = strs.index(b"\x00", nameoff)
            pname = strs[nameoff:send].decode("ascii")
            if cur_node == ["", "chosen"] and pname == "bootargs":
                pval = cmdline.encode("ascii") + b"\x00"
                plen = len(pval)
            elif len(cur_node) == 2 and cur_node[1].startswith("memory") and pname == "reg" and plen == 16:
                # 64-bit addr, 64-bit size (two cells each): replace size with validram!
                a_hi, a_lo, s_hi, s_lo = struct.unpack(">4I", pval)
                pval = struct.pack(">4I", a_hi, a_lo, 0, validram)
            new_s += struct.pack(">III", 3, plen, nameoff) + pval
            while len(new_s) & 3: new_s += b"\x00"
        elif tok == 4: # FDT_NOP
            new_s += struct.pack(">I", 4)
        elif tok == 9: # FDT_END
            new_s += struct.pack(">I", 9)
            break
        else:
            raise ValueError(f"Unknown FDT token {tok} at {p-4}")
    assert injected, "Failed to find /chosen node in DTB!"

    # Reassemble FDT header + rsvmap + new_s + strs
    new_off_rsv    = 40
    new_off_struct = new_off_rsv + len(rsvmap)
    new_off_str    = new_off_struct + len(new_s)
    new_total      = (new_off_str + len(strs) + 7) & ~7
    hdr = struct.pack(
        ">10I",
        0xD00DFEED, new_total, new_off_struct, new_off_str, new_off_rsv,
        version, last_comp, boot_cpuid, len(strs), len(new_s)
    )
    out = bytearray(hdr) + rsvmap + new_s + strs
    while len(out) < new_total: out += b"\x00"
    return bytes(out)

# 1. Build external initrd.cpio
llama_bflt  = open(f"{INC}/llama2.bflt", "rb").read()
stories_bin = open(f"{INC}/stories260K_int.bin", "rb").read()
wrapper_sh  = b"#!/bin/sh\nuname -a\n/bin/llama2\n"

cpio = make_cpio_newc([
    ("bin/l",               0o100755, llama_bflt),
    ("stories260K_int.bin", 0o100644, stories_bin),
])
print(f"Built external initrd.cpio: {len(cpio):,} bytes ({len(cpio)/1024:.1f} KB)")

# 2. Load unmodified upstream Linux 6.1.14 Image
img = open(f"{ROOT}/mini-rv32ima/mini-rv32ima/Image", "rb").read()
dtb_txt = open(f"{ROOT}/mini-rv32ima/mini-rv32ima/default64mbdtc.h").read()
hex_vals = re.findall(r"0x[0-9a-fA-F]+", dtb_txt.split("{", 1)[1].split("}", 1)[0])
orig_dtb = bytes(int(h, 16) for h in hex_vals)

# Layout in 10.0 MB RAM:
#   [0x000000 .. len(img))       : Unmodified Linux 6.1.14 Image (~3.3 MB)
#   [initrd_off .. initrd_end)   : External initrd.cpio (~422 KB), page-aligned right below DTB!
#   [dtb_off .. dtb_off+len(dtb)): Patched DTB (4KB aligned below MiniRV32IMAState)
dtb_reserve = 4096
dtb_off = RAM_SIZE - dtb_reserve - 4096  # 0x9FE000
initrd_size_aligned = (len(cpio) + 4095) & ~4095
initrd_off = dtb_off - initrd_size_aligned
assert initrd_off > len(img) + 1024 * 1024, "Collision with kernel!"

# validram must include initrd_off..initrd_off+len(cpio) so Linux can read initrd before freeing it!
# Keep validram = dtb_off (same as before -> Linux reserves initrd automatically via early_init_dt_check_for_initrd!)
dtb = patch_dtb_with_initrd(
    orig_dtb,
    cmdline="console=hvc0 rdinit=/bin/sh",
    validram=dtb_off,
    initrd_start=RAM_BASE + initrd_off,
    initrd_end=RAM_BASE + initrd_off + len(cpio),
)
assert len(dtb) <= dtb_reserve

ram = bytearray(RAM_SIZE)
ram[:len(img)] = img
ram[initrd_off:initrd_off + len(cpio)] = cpio
ram[dtb_off:dtb_off + len(dtb)] = dtb

out_ram = f"{INC}/ram_inception_10mb.bin"
open(out_ram, "wb").write(ram)
print(f"Wrote {out_ram} ({len(ram):,} bytes)")
print(f"  Image : 0x{RAM_BASE:08x} .. 0x{RAM_BASE+len(img):08x}")
print(f"  initrd: 0x{RAM_BASE+initrd_off:08x} .. 0x{RAM_BASE+initrd_off+len(cpio):08x} ({len(cpio):,} B)")
print(f"  DTB_PA: 0x{RAM_BASE+dtb_off:08x} ({len(dtb)} B)")
