# QwenLinux

**Unmodified mainline Linux 6.1.14 (`riscv32 GNU/Linux`) booted directly inside `Qwen3_5ForCausalLM` weights — zero gradient descent, zero custom PyTorch ops, 10.0 MB of native O(1) Gated DeltaNet RAM.**

*By [Fermion Research](https://fermionresearch.com) — Apache 2.0.*

![Neural Inception Console](assets/qwenlinux_card1_inception.png)

## Overview

We compiled a complete 32-bit RISC-V computer (`RV32IMA + Zicsr + Machine-Mode Traps + MRET + 64-bit CLINT Timer + hvc0 UART`) plus **10.0 MB of real mutable RAM** directly into the weights of an **unmodified HuggingFace `Qwen3_5ForCausalLM`** merged with **`Qwen/Qwen3.5-0.8B`** (`46` layers total: `L0..L21` compiled CPU + GDN RAM, `L22..L45` all 24 stock `Qwen/Qwen3.5-0.8B` layers intact).

- **Run 1 (Interactive Linux 6.1.14 Shell):** `287,990,241` consecutive forward passes (`45,000,915` RV32IMA instructions), `0` bit errors, live `~ # uname -a` and `~ # ls /` ([logs/linux_console_clean.txt](logs/linux_console_clean.txt)).
- **Run 2 (Neural Inception — Transformer → Linux → Transformer):** `427,500,002` consecutive forward passes (`51,512,377` RV32IMA instructions), `0` bit errors — boots Linux 6.1.14, mounts `initramfs`, runs an inner **4-bit quantized 5-layer Llama-2 transformer** (`260K` params, `Q4_0`, `7.7 KB` zero-libc RV32IMA binary), outputs `" Once upon a time, there was a boy named Timmy."`, and returns cleanly to `~ # ` ([logs/inception_console_clean.txt](logs/inception_console_clean.txt)).
- **English Chat Preserved:** Exact same checkpoint retains stock `Qwen/Qwen3.5-0.8B` English chat (`KL = 0.0005 – 0.0021`, `max_cpu_logit = 0.0000`).
- **Bit-Exact Verification:**
  - `3,800 / 3,800` tokens (`100.000%`) bit-exact on full 46-layer HuggingFace `Qwen3_5ForCausalLM.forward()` in `bfloat16` (`5.1 tok/s`).
  - `2,000 / 2,000` tokens (`100.000000%`) bit-identical between dense 46-layer HF PyTorch, sparse CUDA (`21,654 tok/s` on 1× NVIDIA L4), and single-core pure C++ (`27,061 tok/s` on 1 MacBook CPU core).

![Bit-Exact Throughput Comparison](assets/qwenlinux_card2_throughput.png)

## Quickstart: Run on Your Laptop (Zero GPU)

Download the compiled weights (`1.06 MB`) and 10 MB RAM images (~21 MB total) from HuggingFace (`FermionResearch/QwenLinux-0.8B`), compile `qwen_linux_cpu.cpp`, and boot Linux inside Qwen's weights on a single CPU core:

```bash
# 1. Download compiled weights + RAM images (~21 MB total)
hf download FermionResearch/QwenLinux-0.8B \
  qwen_linux_weights.bin ram_10mb.bin ram_inception_10mb.bin \
  --local-dir ./weights

# 2. Build the bit-exact pure-C++ executor
clang++ -O3 -std=c++17 qwen_linux_cpu.cpp -o qwen_linux_cpu

# 3. Write a 2,000-token trace to compare against 46-layer HuggingFace PyTorch
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 1000000 "" 2000

# 4. Boot mainline Linux 6.1.14 interactively (saves a snapshot at `~ # `)
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 50000000 "uname -a\nls /" 0 --save-prompt linux_prompt.snap

# 5. Run Neural Inception (Linux 6.1.14 -> inner 4-bit 5-layer Llama-2)
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_inception_10mb.bin 809fe000 60000000 "l" 0
```

### CUDA Executor (NVIDIA GPU)

```bash
nvcc -O3 -arch=sm_89 qwen_linux_cuda.cu -o qwen_linux_cuda
./qwen_linux_cuda weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 50000000 "uname -a\nls /" 0
```

## Architecture & Verification

![46-Layer Architecture](assets/qwenlinux_card4_architecture.png)

![Verification and Specs Table](assets/qwenlinux_card3_verification.png)

## Repository Layout

```text
.
├── qwen_hdl.py              # Exact bfloat16 neural-HDL primitives (8x4-bit CLA adder, differential GDN RAM)
├── rv32ima_spec.py          # Bit-exact CMD[0..31] token-bus microarchitecture spec
├── rv32ima_compiler.py      # Full 46-layer Qwen3_5ForCausalLM compiler, Qwen3.5-0.8B merger, HF verifier
├── qwen_linux_cpu.cpp       # Single-core pure-C++ bit-exact sparse executor (27,061 tok/s on MacBook)
├── qwen_linux_cuda.cu       # Persistent 1-SM CUDA bit-exact sparse executor (21,654 tok/s on NVIDIA L4)
├── inception/               # Build pipeline for the 7.7 KB zero-libc RV32IMA 4-bit Llama-2 initrd payload
│   ├── llama2_rv32.c
│   ├── linker.ld
│   ├── build_bflt.py
│   ├── build_inception_ram.py
│   └── export_stories260k_int.py
├── logs/                    # Verbatim UART console outputs and full execution transcripts
│   ├── linux_console_clean.txt
│   ├── linux_boot_transcript.log
│   ├── inception_console_clean.txt
│   └── inception_transcript.log
└── assets/                  # Architecture, verification, throughput, and console graphics
```

## Links

- **Blog:** https://fermionresearch.com/research/qwenlinux
- **Weights & RAM Images:** https://huggingface.co/FermionResearch/QwenLinux-0.8B
- **Research:** https://fermionresearch.com/research/
- **Site:** https://fermionresearch.com
- **Careers:** https://fermionresearch.com/careers/

## License

Apache 2.0. See [LICENSE](LICENSE). Third-party components keep their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
