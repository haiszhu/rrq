// Block-32 AMX/NEON kernel; source normals carry q to shorten D reduction.
// Apple ARM64 ABI; FP64 AMX geometry, NEON sqrt/divide and S/D summation.
// x0=n (>=8), x1=m (positive multiple of 8); only floor(n/8)*8 sources read.
// x2=packed source fields, x3=q, x4=packed targets, x5=interleaved S/D outputs.
// x6 points to two page-aligned 4096-byte payloads on distinct pages.
// X=[-2sx,-2sy,-2sz,q*nx,q*ny,q*nz,-s.(q*n),s.s], Y=[tx,ty,tz,t.t].
// Call-local centered coordinates; each source field/target field has 8 lanes.
// Issue complete STZ blocks before NEON reads. Every old NEON read precedes
// overwriting its buffer. X/Y uses precede replacement. Fill, alternate, drain
// are one instruction stream; hardware interlocks resolve outstanding accesses.
// Caller owns AMX state for this call; SET/CLR once, no per-block fence.
// Encodings follow corsix/amx documentation; numerical body authored here.
.text
.macro GEOM_FMA operand
    movz x11,#(\operand & 65535)
    movk x11,#((\operand >> 16) & 65535),lsl #16
    .word (0x201140 | 11)
.endm
.macro GEOM_TILE dest
    mov x12,x7
    .irp row,0,2,4,6
        mov x10,#(0x4000000000000000 | (\row<<56))
        orr x10,x12,x10
        .word (0x201000 | 10)   // pair load into independent X rows
        add x12,x12,#128
    .endr
    add x7,x7,#512
    GEOM_FMA 0x18070000         // Z group 0 := source squared norm
    GEOM_FMA 0x200000c0         // add target squared norm (Y3)
    GEOM_FMA 0x00000000         // -2*sx*tx
    GEOM_FMA 0x00010040         // -2*sy*ty
    GEOM_FMA 0x00020080         // -2*sz*tz
    GEOM_FMA 0x18160000         // Z group 1 := -s.dot(q*n)
    GEOM_FMA 0x00130000         // q*nx*tx
    GEOM_FMA 0x00140040         // q*ny*ty
    GEOM_FMA 0x00150080         // q*nz*tz
    mov x12,\dest
    .irp target,0,1,2,3,4,5,6,7
        mov x10,#(0x4000000000000000 | (\target*8<<56))
        orr x10,x12,x10
        .word (0x2010a0 | 10)   // adjacent Z rows: r2[8], dot[8]
        add x12,x12,#128
    .endr
.endm
// Explicit register arguments keep the assembler's register syntax ordinary.
.macro GEOM_D inv,offset,acc
    ldr q24,[x19,#\offset]
    fmul v25.2d,v\inv\().2d,v\inv\().2d
    fmul v25.2d,v25.2d,v\inv\().2d
    fmla v\acc\().2d,v24.2d,v25.2d
.endm
.macro GEOM_TARGET t,sa,da
    ldp q16,q17,[x19,#(\t*128)]
    ldp q18,q19,[x19,#(\t*128+32)]
    fsqrt v16.2d,v16.2d
    fsqrt v17.2d,v17.2d
    fsqrt v18.2d,v18.2d
    fsqrt v19.2d,v19.2d
    fdiv v16.2d,v31.2d,v16.2d
    fdiv v17.2d,v31.2d,v17.2d
    fdiv v18.2d,v31.2d,v18.2d
    fdiv v19.2d,v31.2d,v19.2d
    fmla v\sa\().2d,v20.2d,v16.2d
    GEOM_D 16,(\t*128+64),\da
    fmla v\sa\().2d,v21.2d,v17.2d
    GEOM_D 17,(\t*128+80),\da
    fmla v\sa\().2d,v22.2d,v18.2d
    GEOM_D 18,(\t*128+96),\da
    fmla v\sa\().2d,v23.2d,v19.2d
    GEOM_D 19,(\t*128+112),\da
.endm
.macro GEOM_CONSUME
    ldp q20,q21,[x8],#32
    ldp q22,q23,[x8],#32
    GEOM_TARGET 0,0,1
    GEOM_TARGET 1,2,3
    GEOM_TARGET 2,4,5
    GEOM_TARGET 3,6,7
    GEOM_TARGET 4,8,9
    GEOM_TARGET 5,10,11
    GEOM_TARGET 6,12,13
    GEOM_TARGET 7,14,15
.endm
.macro AMX_GEOMETRY name,block
.p2align 4
.globl _\name
_\name:
    stp d8,d9,[sp,#-112]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    stp x19,x20,[sp,#64]
    stp x21,x22,[sp,#80]
    stp x23,x24,[sp,#96]
    ldp x19,x20,[x6]
    mov x22,x1
    nop
    nop
    nop
    .word 0x201220
Lgeometry_targets\@:
    movi v0.2d,#0
    movi v1.2d,#0
    movi v2.2d,#0
    movi v3.2d,#0
    movi v4.2d,#0
    movi v5.2d,#0
    movi v6.2d,#0
    movi v7.2d,#0
    movi v8.2d,#0
    movi v9.2d,#0
    movi v10.2d,#0
    movi v11.2d,#0
    movi v12.2d,#0
    movi v13.2d,#0
    movi v14.2d,#0
    movi v15.2d,#0
    fmov v31.2d,#1.0
    mov x10,#0x4000000000000000
    orr x10,x4,x10
    .word (0x201020 | 10)
    add x12,x4,#128
    mov x10,#0x4200000000000000
    orr x10,x12,x10
    .word (0x201020 | 10)
    mov x7,x2
    mov x8,x3
    lsr x9,x0,#3
    mov x23,#(\block/8)
    cmp x9,x23
    csel x23,x9,x23,lo
    mov x14,x23
    mov x15,x19
Lgeometry_fill\@:
    GEOM_TILE x15
    add x15,x15,#1024
    subs x14,x14,#1
    b.ne Lgeometry_fill\@
    subs x9,x9,x23
    b.eq Lgeometry_drain\@
Lgeometry_pipeline\@:
    mov x24,#(\block/8)
    cmp x9,x24
    csel x24,x9,x24,lo
    mov x14,x24
    mov x15,x20
Lgeometry_produce\@:
    GEOM_TILE x15
    add x15,x15,#1024
    subs x14,x14,#1
    b.ne Lgeometry_produce\@
    mov x14,x23
Lgeometry_consume\@:
    GEOM_CONSUME
    add x19,x19,#1024
    subs x14,x14,#1
    b.ne Lgeometry_consume\@
    sub x19,x19,x23,lsl #10
    mov x21,x19
    mov x19,x20
    mov x20,x21
    mov x23,x24
    subs x9,x9,x24
    b.ne Lgeometry_pipeline\@
Lgeometry_drain\@:
    mov x14,x23
Lgeometry_last\@:
    GEOM_CONSUME
    add x19,x19,#1024
    subs x14,x14,#1
    b.ne Lgeometry_last\@
    sub x19,x19,x23,lsl #10
    faddp d0,v0.2d
    str d0,[x5,#0]
    faddp d1,v1.2d
    str d1,[x5,#8]
    faddp d2,v2.2d
    str d2,[x5,#16]
    faddp d3,v3.2d
    str d3,[x5,#24]
    faddp d4,v4.2d
    str d4,[x5,#32]
    faddp d5,v5.2d
    str d5,[x5,#40]
    faddp d6,v6.2d
    str d6,[x5,#48]
    faddp d7,v7.2d
    str d7,[x5,#56]
    faddp d8,v8.2d
    str d8,[x5,#64]
    faddp d9,v9.2d
    str d9,[x5,#72]
    faddp d10,v10.2d
    str d10,[x5,#80]
    faddp d11,v11.2d
    str d11,[x5,#88]
    faddp d12,v12.2d
    str d12,[x5,#96]
    faddp d13,v13.2d
    str d13,[x5,#104]
    faddp d14,v14.2d
    str d14,[x5,#112]
    faddp d15,v15.2d
    str d15,[x5,#120]
    add x4,x4,#256
    add x5,x5,#128
    subs x22,x22,#8
    b.ne Lgeometry_targets\@
    nop
    nop
    nop
    .word 0x201221
    ldp x19,x20,[sp,#64]
    ldp x21,x22,[sp,#80]
    ldp x23,x24,[sp,#96]
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#112
    ret

 .endm
AMX_GEOMETRY lp16_lap3dsd_amx32,32

// Direct Sn/Dn: four sources per iteration, one target. Source normals enter the sum.
// x2=SoA x/y/z/q/[nx/ny/nz], x3=targets, x4=outputs [Snx,Sny,Snz,Dnx,Dny,Dnz].
// v0..5 and v6..11 partial sums; v12..15 normals/dot; v18..25 displacements/inverses.
.macro LAPN_PAIR dx,dy,dz,inv,a0,a1,a2,a3,a4,a5,g,h,x
    ldr q26,[x8],#16
.if \x
    ldr q16,[x13],#16
    fmls v26.2d,v16.2d,v17.2d
.endif
    fmul v27.2d,v26.2d,v\inv\().2d
    fmul v27.2d,v27.2d,v\inv\().2d
    fmul v\dx\().2d,v\dx\().2d,v\inv\().2d
    fmul v\dy\().2d,v\dy\().2d,v\inv\().2d
    fmul v\dz\().2d,v\dz\().2d,v\inv\().2d
.if \g
    fmls v\a0\().2d,v\dx\().2d,v27.2d
    fmls v\a1\().2d,v\dy\().2d,v27.2d
    fmls v\a2\().2d,v\dz\().2d,v27.2d
.endif
.if \h
    fmul v\inv\().2d,v\inv\().2d,v27.2d
    ldr q12,[x10],#16
    ldr q13,[x11],#16
    ldr q14,[x12],#16
    fmul v15.2d,v\dx\().2d,v12.2d
    fmla v15.2d,v\dy\().2d,v13.2d
    fmla v15.2d,v\dz\().2d,v14.2d
    fmov v26.2d,#3.0
    fmul v15.2d,v15.2d,v26.2d
    fmls v12.2d,v\dx\().2d,v15.2d
    fmls v13.2d,v\dy\().2d,v15.2d
    fmls v14.2d,v\dz\().2d,v15.2d
    fmla v\a3\().2d,v12.2d,v\inv\().2d
    fmla v\a4\().2d,v13.2d,v\inv\().2d
    fmla v\a5\().2d,v14.2d,v\inv\().2d
.endif
.endm
// With x, x5 holds one s per target and source field 7 holds u: each source
// weight q becomes q-s*u, the density minus the target's sigma_x.
.macro LAPN_BODY g,h,x
.if \x
    mov x14,x5
.endif
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    fmov v28.2d,#1.0
Llapn_target\@:
    movi v0.2d,#0
    movi v1.2d,#0
    movi v2.2d,#0
    movi v3.2d,#0
    movi v4.2d,#0
    movi v5.2d,#0
    movi v6.2d,#0
    movi v7.2d,#0
    movi v8.2d,#0
    movi v9.2d,#0
    movi v10.2d,#0
    movi v11.2d,#0
    ld1r {v29.2d},[x3],#8
    ld1r {v30.2d},[x3],#8
    ld1r {v31.2d},[x3],#8
.if \x
    ld1r {v17.2d},[x14],#8
.endif
    mov x5,x2
    add x6,x5,x0,lsl #3
    add x7,x6,x0,lsl #3
    add x8,x7,x0,lsl #3
    add x10,x8,x0,lsl #3
    add x11,x10,x0,lsl #3
    add x12,x11,x0,lsl #3
.if \x
    add x13,x12,x0,lsl #3
.endif
    lsr x9,x0,#2
Llapn_source\@:
    ldp q18,q21,[x5],#32
    ldp q19,q22,[x6],#32
    ldp q20,q23,[x7],#32
    fsub v18.2d,v29.2d,v18.2d
    fsub v21.2d,v29.2d,v21.2d
    fsub v19.2d,v30.2d,v19.2d
    fsub v22.2d,v30.2d,v22.2d
    fsub v20.2d,v31.2d,v20.2d
    fsub v23.2d,v31.2d,v23.2d
    fmul v24.2d,v18.2d,v18.2d
    fmul v25.2d,v21.2d,v21.2d
    fmla v24.2d,v19.2d,v19.2d
    fmla v25.2d,v22.2d,v22.2d
    fmla v24.2d,v20.2d,v20.2d
    fmla v25.2d,v23.2d,v23.2d
    fsqrt v24.2d,v24.2d
    fsqrt v25.2d,v25.2d
    fdiv v24.2d,v28.2d,v24.2d
    fdiv v25.2d,v28.2d,v25.2d
    LAPN_PAIR 18,19,20,24,0,1,2,3,4,5,\g,\h,\x
    LAPN_PAIR 21,22,23,25,6,7,8,9,10,11,\g,\h,\x
    subs x9,x9,#1
    b.ne Llapn_source\@
    fadd v0.2d,v0.2d,v6.2d
    faddp d0,v0.2d
    str d0,[x4,#0]
    fadd v1.2d,v1.2d,v7.2d
    faddp d1,v1.2d
    str d1,[x4,#8]
    fadd v2.2d,v2.2d,v8.2d
    faddp d2,v2.2d
    str d2,[x4,#16]
    fadd v3.2d,v3.2d,v9.2d
    faddp d3,v3.2d
    str d3,[x4,#24]
    fadd v4.2d,v4.2d,v10.2d
    faddp d4,v4.2d
    str d4,[x4,#32]
    fadd v5.2d,v5.2d,v11.2d
    faddp d5,v5.2d
    str d5,[x4,#40]
    add x4,x4,#48
    subs x1,x1,#1
    b.ne Llapn_target\@
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
.endm
// The D gradient alone takes x5: zero keeps the plain loop (aligned as a
// symbol of its own), otherwise the per-target sigma_x loop.
.macro LAPN name,g,h
.p2align 4
.globl _\name
_\name:
.if \h && !\g
    cbnz x5,Llapn_x\@
.p2align 4
.endif
    LAPN_BODY \g,\h,0
.if \h && !\g
.p2align 4
Llapn_x\@:
    LAPN_BODY \g,\h,1
.endif
.endm
LAPN lp16_lap3dsn_neon4,1,0
LAPN lp16_lap3ddn_neon4,0,1
LAPN lp16_lap3dsdn_neon4,1,1
