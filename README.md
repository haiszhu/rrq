# rrq-pipeline16

16th order only pipeline redo, layer potential evaluation on-the-fly, not quadrature weights.

## Layout(outdated)
- `src/`
- `utils/`
- `external/`: rrq-pipeline16 branches [LineQuaaadrature](https://github.com/haiszhu/LineQuaaadrature), [QuatApproximation](https://github.com/haiszhu/QuatApproximation), and [kd-tree](https://github.com/taiya/kdtree) submodules.

## References
1. Hai Zhu, and Shravan Veerapaneni. 2022. “High-Order Close Evaluation of Laplace Layer Potentials: A Differential Geometric Approach.” *SIAM Journal on Scientific Computing*.
2. Shidong Jiang, and Hai Zhu. 2026. “Recursive reduction quadrature for the evaluation of Laplace layer potentials in three dimensions.” *Communications on Pure and Applied Mathematics*.

## Supported kernels

- A set of kernels on CPU and GPU: $\mathcal{K}=\lbrace\Delta u=0;\ (\Delta+k^2)u=0;\ \mu\Delta\mathbf{u}-\nabla p=0,\ \nabla \cdot\mathbf{u}=0\rbrace\times\lbrace\mathcal{S},\mathcal{D},\mathcal{S}',\mathcal{D}'\rbrace\times\lbrace\text{on-surface},\text{off-surface}\rbrace$

- rrq-pipeline16: $\mathcal{K}_{\mathrm{rrq16}}=\mathcal{K}$, no Stokes pressure, and FP32 Stokes also has issues...

- wish list: complexification and better code unification

## Purpose

A collection of quadrature routines I wrote following RRQ quadrature weights implementation. The goal is to (in order of urgency): 1. eliminate adaptive integration for solid-angle evaluation; 2. fix relative high aspect ratio patch evaluation issue; 3. investigate the accuracy and performance (which seems ok on a few platforms I have access to) of on-the-fly evaluation; 4. extend the implementation across all target kernels on CPUs and GPUs. $order=16$ only at the moment.

## To do list

* (to do) rrq4 and rrq8
* (to do) AVX512, which I currently do not have easy access to.
* (to do) more testing