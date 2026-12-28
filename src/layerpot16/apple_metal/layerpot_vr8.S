// The source of step 3 at order 8, compiled on the device.
    .section __TEXT,__const
    .globl _lp8_metal_source
_lp8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot_vr8.metal"
    .byte 0
