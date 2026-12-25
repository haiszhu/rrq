// The kernel source, compiled when the first plan of a layer is created: the
// Command Line Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _rrq8_metal_source
_rrq8_metal_source:
    .incbin "rrq8_head.metal"
    .incbin "../patchgeom16/apple_metal/vr8.metal"
    .incbin "rrq8_mid.metal"
    .incbin "../../external/QuatApproximation/src/quatapprox16/apple_metal/fit_vr8.metal"
    .incbin "../../external/QuatApproximation/src/quatapprox16/apple_metal/edges_vr8.metal"
    .incbin "rrq8_close.metal"
    .byte 0
