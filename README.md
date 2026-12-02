# QwenLinux

QwenLinux boots unmodified mainline Linux 6.1.14 inside the weights of Qwen3.5-0.8B. We compiled a 32-bit RISC-V computer with 10 MB of RAM into a standard HuggingFace `Qwen3_5ForCausalLM`, without any training and without custom operators, and ordinary token-by-token generation runs it.

By [Fermion Research](https://fermionresearch.com). Read the full write-up on [our blog](https://fermionresearch.com/research/qwenlinux).

![Linux running a story model inside Qwen3.5](assets/qwenlinux_card1_inception.png)

## What it does

The model holds an RV32IMA computer with Zicsr, machine-mode traps, a 64-bit CLINT timer, a console and 10.0 MB of RAM. It is 46 layers deep. Layers L0 to L21 hold the compiled computer and its RAM, and layers L22 to L45 are all 24 original `Qwen/Qwen3.5-0.8B` layers. The hidden size is 2,304 and `rms_norm_eps` is 1.25e-7.

In the first run, 287,990,241 forward passes in a row (45,000,915 RISC-V instructions) booted Linux to a shell and ran `uname -a` and `ls /` with no errors ([logs/linux_console_clean.txt](logs/linux_console_clean.txt)).

In the second run, 427,500,002 forward passes (51,512,377 instructions) booted Linux, unpacked an initramfs and ran a 4-bit, 5-layer Llama-2 model with 260K parameters, packed into a 7.7 KB RISC-V program. It wrote "Once upon a time, there was a boy named Timmy." and returned to the prompt, with no errors ([logs/inception_console_clean.txt](logs/inception_console_clean.txt)).

The same checkpoint still chats as `Qwen/Qwen3.5-0.8B`, with a KL divergence between 0.0005 and 0.0021 from the stock model.

The full 46-layer `Qwen3_5ForCausalLM.forward()` in bfloat16 got 3,800 of 3,800 test tokens right. The CUDA executor (21,654 tokens per second on one NVIDIA L4) and the C++ executor (27,061 tokens per second on one MacBook CPU core) both match it on 2,000 of 2,000 tokens.

![Tokens per second](assets/qwenlinux_card2_throughput.png)

## Run it on your laptop

You need the compiled weights (1.06 MB) and the two 10 MB RAM images from Hugging Face.

```bash
# 1. download the weights and RAM images
hf download FermionResearch/QwenLinux-0.8B \
  qwen_linux_weights.bin ram_10mb.bin ram_inception_10mb.bin \
  --local-dir ./weights

# 2. build the C++ executor
clang++ -O3 -std=c++17 -mcpu=native -ffast-math -fno-finite-math-only qwen_linux_cpu.cpp -o qwen_linux_cpu

# 3. write a 2,000-token trace to compare with HuggingFace PyTorch
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 1000000 "" 2000

# 4. boot Linux 6.1.14 and save a snapshot at the shell prompt
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 50000000 "uname -a\nls /" 0 --save-prompt linux_prompt.snap

# 5. boot Linux and run the story model
./qwen_linux_cpu weights/qwen_linux_weights.bin weights/ram_inception_10mb.bin 809fe000 60000000 "l" 0
```

Once the snapshot is saved, `--load-state linux_prompt.snap` puts you back at the booted shell in under a second.

On an NVIDIA GPU:

```bash
nvcc -O3 -arch=sm_89 qwen_linux_cuda.cu -o qwen_linux_cuda
./qwen_linux_cuda weights/qwen_linux_weights.bin weights/ram_10mb.bin 809ff940 50000000 "uname -a\nls /" 0
```

## Inside the model

![Where the computer lives in the model](assets/qwenlinux_card4_architecture.png)

![Checked against HuggingFace PyTorch](assets/qwenlinux_card3_verification.png)

## Repository layout

```text
.
├── qwen_hdl.py              # bfloat16 circuit library: 8 x 4-bit adder, paired-value RAM, registers
├── rv32ima_spec.py          # token bus specification
├── rv32ima_compiler.py      # 46-layer compiler, Qwen3.5-0.8B merge and HuggingFace checker
├── qwen_linux_cpu.cpp       # single-core C++ executor (27,061 tokens/s on a MacBook core)
├── qwen_linux_cuda.cu       # CUDA executor (21,654 tokens/s on an NVIDIA L4)
├── inception/               # builds the 7.7 KB story-model program and its initrd
├── logs/                    # console output and full run transcripts
└── assets/                  # figures
```

## Links

- Blog: https://fermionresearch.com/research/qwenlinux
- Weights and RAM images: https://huggingface.co/FermionResearch/QwenLinux-0.8B
- Research: https://fermionresearch.com/research/
- Careers: https://fermionresearch.com/careers/

## License

Apache 2.0. See [LICENSE](LICENSE). Third-party components keep their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
