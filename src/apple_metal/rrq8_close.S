// The source of step 8 at order 8, compiled on the device.
    .section __TEXT,__const
    .globl _rrq8_close_source
_rrq8_close_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "rrq8_close.metal"
    .byte 0
