// The source of steps 1 and 2, compiled on the device: the Command Line Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _pg8_metal_source
_pg8_metal_source:
    .incbin "vr8_head.metal"
    .incbin "vr8.metal"
    .byte 0
    .globl _pg4_metal_source
_pg4_metal_source:
    .ascii "#define ORDER 4\n"
    .incbin "vr8_head.metal"
    .incbin "vr4.metal"
    .incbin "vr8.metal"
    .byte 0
    .globl _pg16_metal_source
_pg16_metal_source:
    .incbin "vr16.metal"
    .byte 0
