```text
MATLAB                 bridge                          compiled

rrq_apply_mesh_r64.m   rrq_apply_mesh_r64_mex.m  --->  rrq_apply_mesh_r64
  |    \__________________                                |  src/rrq.f90
  v                       v                               v
rrq_apply_r64.m        rrq_apply_r64_mex.m       --->  rrq_apply_r64
  |    \               (later)                            |  src/rrq_mod.f90
  |     \_________________                                |
  v                       v                               v
pg_route_r64.m         pg_route_r64_mex.m        --->  pg_route_r64
(later)                                                   |  src/patchgeom16/patchgeom.f90
  |    \__________________                                |
  v                       v                               v
pg_classify_r64.m      pg_classify_r64_mex.m     --->  pg16_classify, pg8_classify, pg4_classify
(later)                (later)                            |  src/patchgeom16/orders/vr16.f90, vr8.f90, vr4.f90
                                                          v
                                                       the kernel in src/patchgeom16/<platform>/
                                                       (order 16 has none)
```

```text
top down, from MATLAB            bottom up, from the device
change the mathematics           change the speed

rrq_apply_r64.m                  NEON, AVX, Metal, CUDA
  |                                |
  v                                v
+----------------------------------------------------------------+
| one step: same name, same arguments, same result               |
|                                                                |
| name.m              routine in src/       device function      |
| to read and         the algorithm         the same step        |
| change              in Fortran            on a GPU             |
+----------------------------------------------------------------+
                                 |
                                 v
     the self-test checks them against a reference and each other
```
