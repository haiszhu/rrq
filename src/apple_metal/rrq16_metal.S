// The kernel sources, compiled when a plan is created: the Command Line Tools
// carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _rrq16_metal_source
_rrq16_metal_source:
    .incbin "rrq16_close.metal"
    .byte 0
    .globl _rrq16_metal_source_r32
_rrq16_metal_source_r32:
    .incbin "rrq16_close_r32.metal"
    .byte 0
    .globl _rrq16_stokes_source
_rrq16_stokes_source:
    .incbin "rrq16_stokes.metal"
    .byte 0
    .globl _rrq16_helmholtz_source
_rrq16_helmholtz_source:
    .incbin "rrq16_helmholtz.metal"
    .byte 0
