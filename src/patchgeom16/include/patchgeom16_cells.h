// Reference cells of rrq16_reference_r64, in sixteenths of the two sides from vertex A.
// Each row gives the origin (i,j), signed side and 1 for a square or 0 for a triangle.
#pragma once
#ifdef __CUDACC__
__device__ __constant__
#endif
static const signed char pg16_cells[40][4] = {
    // L3
    {0,0,4,1}, {4,0,4,1}, {8,0,4,1}, {0,4,4,1}, {4,4,4,1}, {0,8,4,1},
    {0,12,4,0}, {4,8,4,0}, {8,4,4,0}, {12,0,4,0},
    // L4 perimeter, then the four larger interior triangles
    {0,0,2,1}, {2,0,2,1}, {4,0,2,1}, {6,0,2,1}, {8,0,2,1}, {10,0,2,1}, {12,0,2,1},
    {0,2,2,1}, {0,4,2,1}, {0,6,2,1}, {0,8,2,1}, {0,10,2,1}, {0,12,2,1},
    {8,8,-2,0}, {4,12,-2,0}, {0,14,2,0}, {2,12,2,0}, {6,10,-2,0}, {4,10,2,0}, {6,8,2,0},
    {12,4,-2,0}, {10,6,-2,0}, {8,6,2,0}, {10,4,2,0}, {12,2,2,0}, {14,0,2,0},
    {2,2,5,0}, {7,7,-5,0}, {2,7,5,0}, {7,2,5,0}
};
