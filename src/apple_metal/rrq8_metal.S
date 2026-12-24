// The kernel source, compiled when the first plan of a layer is created: the
// Command Line Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _rrq8_metal_source
_rrq8_metal_source:
    .incbin "rrq8_metal.metal"
    .byte 0
