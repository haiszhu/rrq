// The kernel source, compiled when a plan is created: the Command Line Tools
// carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _lp16_metal_mid_source
_lp16_metal_mid_source:
    .incbin "lap3d_mid_vr16.metal"
    .byte 0
