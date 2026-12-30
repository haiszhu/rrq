// The sources of step 3 at orders 8 and 4, compiled on the device.
    .section __TEXT,__const
    .globl _lp8_metal_source
_lp8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot_vr8.metal"
    .byte 0
    .globl _lp4_metal_source
_lp4_metal_source:
    .ascii "#define ORDER 4\n"
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr4.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot_vr8.metal"
    .byte 0
