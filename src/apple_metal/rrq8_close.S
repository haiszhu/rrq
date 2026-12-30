// The source of step 8 at orders 8 and 4, compiled on the device.
    .section __TEXT,__const
    .globl _rrq8_close_source
_rrq8_close_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "rrq8_close.metal"
    .byte 0
    .globl _rrq4_close_source
_rrq4_close_source:
    .ascii "#define ORDER 4\n"
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr4.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "rrq8_close.metal"
    .byte 0
