// FP64 Stokes S/D, two targets x two sources, direct coordinate differences.
// Three constant-flag expansions share the schedule; S/D-only skip unused arithmetic.
// x0=n>=2, x1=m positive/even, x2=SoA [sx,sy,sz,nx,ny,nz,qx,qy,qz],
// x3=AoS targets, x4=outputs [Sx,Sy,Sz,Dx,Dy,Dz] per target. q=sw*sigma/(8*pi).
// v0..5 targets; v6..17 twelve partial sums; v18..20 source coordinates;
// v21..23 displacements; v24 inverse distance; v25 dot(q,d)/r^3;
// v26..28 q; v29 scratch; v30 D factor; v31=1. No calls or global state.
.text
.macro STOKES_TARGET x,y,z,sx,sy,sz,dx,dy,dz,s,d
    fsub v21.2d,v\x\().2d,v18.2d
    fsub v22.2d,v\y\().2d,v19.2d
    fsub v23.2d,v\z\().2d,v20.2d
    fmul v24.2d,v21.2d,v21.2d
    fmla v24.2d,v22.2d,v22.2d
    fmla v24.2d,v23.2d,v23.2d
    fsqrt v24.2d,v24.2d
    fmul v25.2d,v21.2d,v26.2d
    fmla v25.2d,v22.2d,v27.2d
    fmla v25.2d,v23.2d,v28.2d
 .if \d
    ldr q29,[x8]
    fmul v30.2d,v21.2d,v29.2d
    ldr q29,[x9]
    fmla v30.2d,v22.2d,v29.2d
    ldr q29,[x10]
    fmla v30.2d,v23.2d,v29.2d
 .endif
    fdiv v24.2d,v31.2d,v24.2d
    fmul v29.2d,v24.2d,v24.2d
    fmul v25.2d,v25.2d,v24.2d
    fmul v25.2d,v25.2d,v29.2d
 .if \d
    fmul v30.2d,v30.2d,v29.2d
    fmul v30.2d,v30.2d,v25.2d
    fmov v29.2d,#6.0
    fmul v30.2d,v30.2d,v29.2d
 .endif
 .if \s
    fmla v\sx\().2d,v26.2d,v24.2d
    fmla v\sy\().2d,v27.2d,v24.2d
    fmla v\sz\().2d,v28.2d,v24.2d
    fmla v\sx\().2d,v21.2d,v25.2d
    fmla v\sy\().2d,v22.2d,v25.2d
    fmla v\sz\().2d,v23.2d,v25.2d
 .endif
 .if \d
    fmla v\dx\().2d,v21.2d,v30.2d
    fmla v\dy\().2d,v22.2d,v30.2d
    fmla v\dz\().2d,v23.2d,v30.2d
 .endif
.endm
.macro STOKES_CORE name,s,d
.p2align 4
.globl _\name
_\name:
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    mov x15,x1
Lsto_targets\@:
    ld1r {v0.2d},[x3],#8
    ld1r {v1.2d},[x3],#8
    ld1r {v2.2d},[x3],#8
    ld1r {v3.2d},[x3],#8
    ld1r {v4.2d},[x3],#8
    ld1r {v5.2d},[x3],#8
    mov x5,x2
    add x6,x5,x0,lsl #3
    add x7,x6,x0,lsl #3
    add x8,x7,x0,lsl #3
    add x9,x8,x0,lsl #3
    add x10,x9,x0,lsl #3
    add x11,x10,x0,lsl #3
    add x12,x11,x0,lsl #3
    add x13,x12,x0,lsl #3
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
    movi v16.2d,#0
    movi v17.2d,#0
    fmov v31.2d,#1.0
    and x14,x0,#-2
Lsto_sources\@:
    ldr q18,[x5],#16
    ldr q19,[x6],#16
    ldr q20,[x7],#16
    ldr q26,[x11],#16
    ldr q27,[x12],#16
    ldr q28,[x13],#16
    STOKES_TARGET 0,1,2,6,7,8,9,10,11,\s,\d
    STOKES_TARGET 3,4,5,12,13,14,15,16,17,\s,\d
    add x8,x8,#16
    add x9,x9,#16
    add x10,x10,#16
    subs x14,x14,#2
    b.ne Lsto_sources\@
    faddp d6,v6.2d
    faddp d7,v7.2d
    faddp d8,v8.2d
    faddp d9,v9.2d
    faddp d10,v10.2d
    faddp d11,v11.2d
    faddp d12,v12.2d
    faddp d13,v13.2d
    faddp d14,v14.2d
    faddp d15,v15.2d
    faddp d16,v16.2d
    faddp d17,v17.2d
    stp d6,d7,[x4],#16
    stp d8,d9,[x4],#16
    stp d10,d11,[x4],#16
    stp d12,d13,[x4],#16
    stp d14,d15,[x4],#16
    stp d16,d17,[x4],#16
    subs x15,x15,#2
    b.ne Lsto_targets\@
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
.endm
STOKES_CORE lp16_sto3dsd_neon,1,1
STOKES_CORE lp16_sto3ds_neon,1,0
STOKES_CORE lp16_sto3dd_neon,0,1

// Tractions, viscosity 1. x0=n positive multiple of4, x1=m>0, x2=SoA
// x/y/z/nx/ny/nz/qx/qy/qz, q=sw*sigma/(4pi); x3=tx,x4=tnx,x5=AoS Sn/Dn.
// v0..11: two independent sets of six partial sums. v12..14:u; v15..17:n;
// v18..20:q; v21:1/r; v22..27:dot products/coefficients; v28..30:tnx.
// v31:scratch. Target coordinates in x19..21. No inner-loop spills or calls.
// With x (the Dn kernel alone, s=0): x6=sigma_x, three per target, which the
// density loses at that target in the same pass, q-w*sigma_x for the tenth SoA
// array w=sw/(4pi). v0..2 then hold sigma_x and v6 the weights; x16 walks w
// and x17 sigma_x.
.macro STOTN_PAIR s0,s1,s2,d0,d1,d2,s,d,x
    ldr q12,[x6],#16
    ldr q13,[x7],#16
    ldr q14,[x8],#16
    dup v31.2d,x19
    fsub v12.2d,v31.2d,v12.2d
    dup v31.2d,x20
    fsub v13.2d,v31.2d,v13.2d
    dup v31.2d,x21
    fsub v14.2d,v31.2d,v14.2d
    fmul v21.2d,v12.2d,v12.2d
    fmla v21.2d,v13.2d,v13.2d
    fmla v21.2d,v14.2d,v14.2d
    fsqrt v21.2d,v21.2d
    fmov v31.2d,#1.0
    fdiv v21.2d,v31.2d,v21.2d
    ldr q18,[x12],#16
    ldr q19,[x13],#16
    ldr q20,[x14],#16
.if \x
    ldr q6,[x16],#16
    fmls v18.2d,v6.2d,v0.2d
    fmls v19.2d,v6.2d,v1.2d
    fmls v20.2d,v6.2d,v2.2d
.endif
.if \s
    // The S-only kernel's sequence, on d before it is normalized.
    fmul v22.2d,v12.2d,v28.2d
    fmla v22.2d,v13.2d,v29.2d
    fmla v22.2d,v14.2d,v30.2d
    fmov v31.2d,#-3.0
    fmul v22.2d,v22.2d,v31.2d  // -3 t.d
    fmul v24.2d,v12.2d,v18.2d
    fmla v24.2d,v13.2d,v19.2d
    fmla v24.2d,v14.2d,v20.2d  // q.d
    fmul v22.2d,v22.2d,v24.2d
    fmul v23.2d,v21.2d,v21.2d
    fmul v22.2d,v22.2d,v21.2d
    fmul v23.2d,v23.2d,v23.2d
    fmul v22.2d,v22.2d,v23.2d
    fmla v\s0\().2d,v12.2d,v22.2d
    fmla v\s1\().2d,v13.2d,v22.2d
    fmla v\s2\().2d,v14.2d,v22.2d
.endif
.if \d
    fmul v12.2d,v12.2d,v21.2d
    fmul v13.2d,v13.2d,v21.2d
    fmul v14.2d,v14.2d,v21.2d
    fmul v22.2d,v12.2d,v28.2d
    fmla v22.2d,v13.2d,v29.2d
    fmla v22.2d,v14.2d,v30.2d  // a=u.t
    fmul v24.2d,v12.2d,v18.2d
    fmla v24.2d,v13.2d,v19.2d
    fmla v24.2d,v14.2d,v20.2d  // c=u.q
    ldr q15,[x9],#16
    ldr q16,[x10],#16
    ldr q17,[x11],#16
    fmul v23.2d,v12.2d,v15.2d
    fmla v23.2d,v13.2d,v16.2d
    fmla v23.2d,v14.2d,v17.2d  // b=u.n
    fmul v25.2d,v28.2d,v15.2d
    fmla v25.2d,v29.2d,v16.2d
    fmla v25.2d,v30.2d,v17.2d  // e=t.n
    fmul v26.2d,v28.2d,v18.2d
    fmla v26.2d,v29.2d,v19.2d
    fmla v26.2d,v30.2d,v20.2d  // f=t.q
    fmul v27.2d,v15.2d,v18.2d
    fmla v27.2d,v16.2d,v19.2d
    fmla v27.2d,v17.2d,v20.2d  // h=n.q
    fmul v25.2d,v25.2d,v24.2d
    fmla v25.2d,v23.2d,v26.2d
    fmov v31.2d,#3.0
    fmul v24.2d,v24.2d,v22.2d
    fmul v24.2d,v24.2d,v31.2d // n coefficient 3ac
    fmul v22.2d,v22.2d,v23.2d
    fmul v22.2d,v22.2d,v31.2d // q coefficient 3ab
    fmul v25.2d,v25.2d,v31.2d
    fmul v23.2d,v23.2d,v24.2d
    fmov v31.2d,#10.0
    fmls v25.2d,v23.2d,v31.2d // u coefficient 3(ec+bf-10abc)
    fadd v27.2d,v27.2d,v27.2d // t coefficient 2h
    fmul v31.2d,v28.2d,v27.2d
    fmla v31.2d,v12.2d,v25.2d
    fmla v31.2d,v15.2d,v24.2d
    fmla v31.2d,v18.2d,v22.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fadd v\d0\().2d,v\d0\().2d,v31.2d
    fmul v31.2d,v29.2d,v27.2d
    fmla v31.2d,v13.2d,v25.2d
    fmla v31.2d,v16.2d,v24.2d
    fmla v31.2d,v19.2d,v22.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fadd v\d1\().2d,v\d1\().2d,v31.2d
    fmul v31.2d,v30.2d,v27.2d
    fmla v31.2d,v14.2d,v25.2d
    fmla v31.2d,v17.2d,v24.2d
    fmla v31.2d,v20.2d,v22.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fmul v31.2d,v31.2d,v21.2d
    fadd v\d2\().2d,v\d2\().2d,v31.2d
.endif
.endm
.macro STOTN_CORE name,s,d,x
.p2align 4
.globl _\name
_\name:
    stp d8,d9,[sp,#-96]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    stp x19,x20,[sp,#64]
    stp x21,x22,[sp,#80]
.if \x
    mov x17,x6
.endif
Lstotn_targets\@:
    ldp x19,x20,[x3],#16
    ldr x21,[x3],#8
    ld1r {v28.2d},[x4],#8
    ld1r {v29.2d},[x4],#8
    ld1r {v30.2d},[x4],#8
    mov x6,x2
    add x7,x6,x0,lsl #3
    add x8,x7,x0,lsl #3
    add x9,x8,x0,lsl #3
    add x10,x9,x0,lsl #3
    add x11,x10,x0,lsl #3
    add x12,x11,x0,lsl #3
    add x13,x12,x0,lsl #3
    add x14,x13,x0,lsl #3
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
.if \x
    add x16,x14,x0,lsl #3
    ld1r {v0.2d},[x17],#8
    ld1r {v1.2d},[x17],#8
    ld1r {v2.2d},[x17],#8
.endif
    lsr x15,x0,#2
Lstotn_sources\@:
    STOTN_PAIR 0,1,2,3,4,5,\s,\d,\x
    STOTN_PAIR 6,7,8,9,10,11,\s,\d,\x
    subs x15,x15,#1
    b.ne Lstotn_sources\@
.if \x
.else
    fadd v0.2d,v0.2d,v6.2d
    faddp d0,v0.2d
    str d0,[x5,#0]
    fadd v1.2d,v1.2d,v7.2d
    faddp d1,v1.2d
    str d1,[x5,#8]
    fadd v2.2d,v2.2d,v8.2d
    faddp d2,v2.2d
    str d2,[x5,#16]
.endif
    fadd v3.2d,v3.2d,v9.2d
    faddp d3,v3.2d
    str d3,[x5,#24]
    fadd v4.2d,v4.2d,v10.2d
    faddp d4,v4.2d
    str d4,[x5,#32]
    fadd v5.2d,v5.2d,v11.2d
    faddp d5,v5.2d
    str d5,[x5,#40]
    add x5,x5,#48
    subs x1,x1,#1
    b.ne Lstotn_targets\@
    ldp x19,x20,[sp,#64]
    ldp x21,x22,[sp,#80]
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#96
    ret
.endm
// The SLP traction alone: -3 (t.d)(q.d) d/|d|^5 for d=x-y, with the target and
// its normal broadcast once in v3..5 and v28..30, so a source pair takes no
// broadcasts or constants. The joint kernel's S part runs the same sequence, so
// the two agree bit for bit. v0..2 and v6..8: two sets of partial sums;
// v12..14: d; v18..20: q; v21: 1/|d|; v22..24 scratch; v26=-3; v31=1.
.macro STOTN_S_PAIR s0,s1,s2
    ldr q12,[x6],#16
    ldr q13,[x7],#16
    ldr q14,[x8],#16
    fsub v12.2d,v3.2d,v12.2d
    fsub v13.2d,v4.2d,v13.2d
    fsub v14.2d,v5.2d,v14.2d
    fmul v21.2d,v12.2d,v12.2d
    fmla v21.2d,v13.2d,v13.2d
    fmla v21.2d,v14.2d,v14.2d
    fsqrt v21.2d,v21.2d
    fdiv v21.2d,v31.2d,v21.2d
    ldr q18,[x12],#16
    ldr q19,[x13],#16
    ldr q20,[x14],#16
    fmul v22.2d,v12.2d,v28.2d
    fmla v22.2d,v13.2d,v29.2d
    fmla v22.2d,v14.2d,v30.2d
    fmul v22.2d,v22.2d,v26.2d  // -3 t.d
    fmul v24.2d,v12.2d,v18.2d
    fmla v24.2d,v13.2d,v19.2d
    fmla v24.2d,v14.2d,v20.2d  // q.d
    fmul v22.2d,v22.2d,v24.2d
    fmul v23.2d,v21.2d,v21.2d
    fmul v22.2d,v22.2d,v21.2d
    fmul v23.2d,v23.2d,v23.2d
    fmul v22.2d,v22.2d,v23.2d
    fmla v\s0\().2d,v12.2d,v22.2d
    fmla v\s1\().2d,v13.2d,v22.2d
    fmla v\s2\().2d,v14.2d,v22.2d
.endm
.p2align 4
.globl _lp16_sto3dsn_neon4
_lp16_sto3dsn_neon4:
    stp d8,d9,[sp,#-16]!
    fmov v31.2d,#1.0
    fmov v26.2d,#-3.0
Lstotn_s_targets:
    ld1r {v3.2d},[x3],#8
    ld1r {v4.2d},[x3],#8
    ld1r {v5.2d},[x3],#8
    ld1r {v28.2d},[x4],#8
    ld1r {v29.2d},[x4],#8
    ld1r {v30.2d},[x4],#8
    mov x6,x2
    add x7,x6,x0,lsl #3
    add x8,x7,x0,lsl #3
    add x12,x8,x0,lsl #5
    add x13,x12,x0,lsl #3
    add x14,x13,x0,lsl #3
    movi v0.2d,#0
    movi v1.2d,#0
    movi v2.2d,#0
    movi v6.2d,#0
    movi v7.2d,#0
    movi v8.2d,#0
    lsr x15,x0,#2
Lstotn_s_sources:
    STOTN_S_PAIR 0,1,2
    STOTN_S_PAIR 6,7,8
    subs x15,x15,#1
    b.ne Lstotn_s_sources
    fadd v0.2d,v0.2d,v6.2d
    faddp d0,v0.2d
    str d0,[x5,#0]
    fadd v1.2d,v1.2d,v7.2d
    faddp d1,v1.2d
    str d1,[x5,#8]
    fadd v2.2d,v2.2d,v8.2d
    faddp d2,v2.2d
    str d2,[x5,#16]
    add x5,x5,#48
    subs x1,x1,#1
    b.ne Lstotn_s_targets
    ldp d8,d9,[sp],#16
    ret
STOTN_CORE lp16_sto3ddn_neon4,0,1,0
STOTN_CORE lp16_sto3ddn_sigma_x_neon4,0,1,1
STOTN_CORE lp16_sto3dsdn_neon4,1,1,0
