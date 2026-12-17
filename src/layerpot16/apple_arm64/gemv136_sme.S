// Streaming/shared-ZA core; called only by the compiler-managed C entry.
// SVL=64 bytes, n rows, 136 columns. Raw column-major P, no padding/packing.
// x0=n x1=P x2=sigma x3=rho. Caller-saved GPRs and z0/z16..31 only.
.text
// Group = four vectors = 32 FP64 output rows; accumulator index = w + offset.
.macro step base,vec,last,pred,sel,off,disp
    ld1d {z\vec\().d-z\last\().d},pn\pred/z,[x\base,#\disp,mul vl]
    fmla za.d[w\sel,\off,vgx4],{z\vec\().d-z\last\().d},z0.d
.endm
.macro result base,vec,last,pred,sel,off,disp
    mov {z\vec\().d-z\last\().d},za.d[w\sel,\off,vgx4]
    st1d {z\vec\().d-z\last\().d},pn\pred,[x\base,#\disp,mul vl]
.endm
.macro block512 op
        \op 6,16,19,8,8,0,0
        \op 6,20,23,8,8,1,4
        \op 6,24,27,8,8,2,8
        \op 6,28,31,8,8,3,12
        \op 6,16,19,8,9,0,16
        \op 6,20,23,8,9,1,20
        \op 6,24,27,8,9,2,24
        \op 6,28,31,8,9,3,28
        \op 15,16,19,8,10,0,0
        \op 15,20,23,8,10,1,4
        \op 15,24,27,8,10,2,8
        \op 15,28,31,8,10,3,12
        \op 15,16,19,8,11,0,16
        \op 15,20,23,8,11,1,20
        \op 15,24,27,8,11,2,24
        \op 15,28,31,8,11,3,28
.endm
.globl _lp16_gemv136_sme_core
.p2align 4
_lp16_gemv136_sme_core:
    cbz x0,Ldone
    lsl x4,x0,#3
    mov x5,#0
Lrows:
    sub x13,x0,x5
    cmp x13,#512
    b.lo Ltail
    zero {za}
    add x6,x1,x5,lsl #3
    mov x7,x2
    mov x14,#136
    mov w8,#0
    mov w9,#4
    mov w10,#8
    mov w11,#12
    ptrue p0.d
    ptrue pn8.d
Lcols:
    ld1rd {z0.d},p0/z,[x7]
    add x7,x7,#8
    add x15,x6,#2048
    block512 step
    add x6,x6,x4
    subs x14,x14,#1
    b.ne Lcols
    add x6,x3,x5,lsl #3
    add x15,x6,#2048
    block512 result
    add x5,x5,#512
    cmp x5,x0
    b.lo Lrows
Ldone:
    ret
// At most two 256-row masked blocks; original column stride remains in x4.
Ltail:
    zero {za}
    add x6,x1,x5,lsl #3
    mov x7,x2
    mov x14,#136
    mov w8,#0
    mov w9,#1
    mov w10,#2
    mov w11,#3
    ptrue p0.d
    add x13,x5,#0
    whilelt pn8.d,x13,x0,vlx4
    add x13,x5,#32
    whilelt pn9.d,x13,x0,vlx4
    add x13,x5,#64
    whilelt pn10.d,x13,x0,vlx4
    add x13,x5,#96
    whilelt pn11.d,x13,x0,vlx4
    add x13,x5,#128
    whilelt pn12.d,x13,x0,vlx4
    add x13,x5,#160
    whilelt pn13.d,x13,x0,vlx4
    add x13,x5,#192
    whilelt pn14.d,x13,x0,vlx4
    add x13,x5,#224
    whilelt pn15.d,x13,x0,vlx4
Ltailcols:
    ld1rd {z0.d},p0/z,[x7]
    add x7,x7,#8
    step 6,16,19,8,8,0,0
    step 6,20,23,9,9,0,4
    step 6,24,27,10,10,0,8
    step 6,28,31,11,11,0,12
    step 6,16,19,12,8,4,16
    step 6,20,23,13,9,4,20
    step 6,24,27,14,10,4,24
    step 6,28,31,15,11,4,28
    add x6,x6,x4
    subs x14,x14,#1
    b.ne Ltailcols
    add x6,x3,x5,lsl #3
    result 6,16,19,8,8,0,0
    result 6,20,23,9,9,0,4
    result 6,24,27,10,10,0,8
    result 6,28,31,11,11,0,12
    result 6,16,19,12,8,4,16
    result 6,20,23,13,9,4,20
    result 6,24,27,14,10,4,24
    result 6,28,31,15,11,4,28
    add x5,x5,#256
    cmp x5,x0
    b.lo Ltail
    ret
