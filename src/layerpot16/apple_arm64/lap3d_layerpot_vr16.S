// NEON kernels for the target gradients of S and D. Apple ARM64 ABI.
.text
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
