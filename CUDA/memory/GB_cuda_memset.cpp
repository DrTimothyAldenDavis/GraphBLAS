//------------------------------------------------------------------------------
// GB_cuda_memset: memset on the GPU
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// The destination arena is always a GPU (arenas 8 and higher).

#include "GB_cuda.hpp"

#undef  GB_FREE_ALL
#define GB_FREE_ALL ;

GrB_Info GB_cuda_memset
(
    void *dest,                 // destination
    const int dest_arena,       // destination arena, or -1 if not known
    const int c,                // value to set
    size_t n                    // # of bytes to set
)
{
    GrB_Info info ;
    if (n == 0) return (GrB_SUCCESS) ;
    int dev = dest_arena - GxB_NARENAS ;
    if (dev < 0) return (GrB_INVALID_VALUE) ;
    CUDA_OK (cudaSetDevice (dev)) ;
    CUDA_OK (cudaMemset (dest, c, n)) ;
    return (GrB_SUCCESS) ;
}

