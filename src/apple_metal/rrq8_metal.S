// The kernel source, compiled when the first plan of a layer is created: the
// Command Line Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _rrq8_metal_source
_rrq8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "rrq8_mid.metal"
    .incbin "quatapprox16/apple_metal/fit_vr8.metal"
    .incbin "rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "linepot16/apple_metal/uniform_vr8.metal"
    .incbin "solidangle16/apple_metal/angle_vr8.metal"
    .incbin "quatapprox16/apple_metal/edges_vr8.metal"
    .incbin "rrq8_close.metal"
    .byte 0
