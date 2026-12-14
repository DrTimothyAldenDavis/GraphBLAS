//------------------------------------------------------------------------------
// GraphBLAS/CUDA/GB_cuda_matrix_prefetch: prefetch a matrix to a GPU or the CPU
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// This file: Copyright (c) 2024-2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_cuda.hpp"

#define GB_FREE_ALL ;

GrB_Info GB_cuda_matrix_prefetch
(
    GrB_Matrix A,
    int which,              // which compents to prefetch (phybix control)
    int device,             // GPU device (0 to #gpus-1) or cudaCpuDeviceId (-1)
    cudaStream_t stream
)
{

    GrB_Info info ;
    const int64_t anvec = A->nvec ;
    const int64_t anz = GB_nnz_held (A) ;

    size_t psize = A->p_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
    size_t jsize = A->j_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
    size_t isize = A->i_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;

    // CUDA 13.2 replaced cudaMemPrefetchAsync (ptr, size, int device, stream)
    // with a cudaMemLocation-based signature.  Map the old "device" sentinel
    // (a GPU ordinal, or cudaCpuDeviceId) onto a cudaMemLocation.
    cudaMemLocation loc ;
    if (device == cudaCpuDeviceId)
    {
        // host destination: for a host location the id selects the NUMA node,
        // which we do not distinguish here, so node 0 is used.
        loc.type = cudaMemLocationTypeHost ;
        loc.id   = 0 ;
    }
    else
    {
        loc.type = cudaMemLocationTypeDevice ;
        loc.id   = device ;
    }

    if (A->p != NULL && (which & GB_PREFETCH_P))
    {
        CUDA_OK (cudaMemPrefetchAsync (A->p, (anvec+1) * psize,
            loc, 0, stream)) ;
    }

    if (A->h != NULL && (which & GB_PREFETCH_H) && anvec > 0)
    {
//      printf ("\n------ fetching A->h: anvec %ld, jsize %ld\n",
//          anvec, jsize) ;
//      GB_matvec_check (A, "A for Prefetch A->h", 3, NULL, "matrix") ;
        CUDA_OK (cudaMemPrefetchAsync (A->h, anvec * jsize,
            loc, 0, stream)) ;
    }

    if (A->Y != NULL && (which & GB_PREFETCH_Y))
    {
        // prefetch the hyper_hash: A->Y->p, A->Y->i, and A->Y->x
        GB_OK (GB_cuda_matrix_prefetch (A->Y, GB_PREFETCH_PIX,
            device, stream)) ;
    }

    if (A->b != NULL && (which & GB_PREFETCH_B) && anz > 0)
    {
        CUDA_OK (cudaMemPrefetchAsync (A->b, anz * sizeof (int8_t),
            loc, 0, stream)) ;
    }

    if (A->i != NULL && (which & GB_PREFETCH_I) && anz > 0)
    {
        CUDA_OK (cudaMemPrefetchAsync (A->i, anz * isize,
            loc, 0, stream)) ;
    }

    uint64_t xnz = (A->iso ? 1:anz) ;
    if (A->x != NULL && (which & GB_PREFETCH_X) && xnz > 0)
    {
        CUDA_OK (cudaMemPrefetchAsync (A->x, xnz * A->type->size,
            loc, 0, stream)) ;
    }

    return (GrB_SUCCESS) ;
}

