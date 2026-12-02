# Third-party notices

Fermion Research code in this repository is released under the Apache License 2.0 (see LICENSE). The components below are third-party works under their own licences.

## Linux kernel and root filesystem (RAM images)

The RAM images `ram_10mb.bin` and `ram_inception_10mb.bin` (distributed on Hugging Face) contain a prebuilt Linux 6.1.14 kernel image and a BusyBox-based root filesystem built with Buildroot 2023.02 for the riscv-minimal-nommu target. The Linux kernel and BusyBox are licensed under the GNU General Public License, version 2. Corresponding source: Linux 6.1.14 from https://kernel.org, BusyBox and Buildroot 2023.02 from https://buildroot.org, with the build configuration published at https://github.com/cnlohr/mini-rv32ima.

## mini-rv32ima

The RAM layout, device tree and kernel image follow mini-rv32ima.

MIT License. Copyright (c) 2022 CNLohr.

## llama2.c and the stories260K model

`inception/llama2_rv32.c` is an integer port of the llama2.c inference code, and `ram_inception_10mb.bin` contains a quantized copy of the stories260K model and its tokenizer.

MIT License. Copyright (c) 2023 Andrej.

## MIT License text

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
