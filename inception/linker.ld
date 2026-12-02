ENTRY(_start)
SECTIONS {
    . = 0x0;
    .text : {
        *(.text._start)
        *(.text .text.*)
        *(.rodata .rodata.*)
        . = ALIGN(16);
    }
    _data_start = .;
    .data : {
        *(.data .data.*)
        *(.sdata .sdata.*)
        . = ALIGN(16);
    }
    _data_end = .;
    .bss : {
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(16);
    }
    _bss_end = .;
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.riscv.attributes) }
}
