//------------------------------------------------------------------------------
// GB_cuda_memcpy: copy memory from CPU to GPU, or within GPU(s)
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// The source arena can be any valid arena: 0 to 7 (GxB_NARENAS-1) denotes a
// CPU arena, while arenas 8 and higher denote a GPU arena.  If an arena is
// negative, it's unknown but somewhere on the CPU (on the stack, or passed to
// GraphBLAS as a plain C pointer).  This method is called if either the source
// or destination (or both) are on a GPU.

#include "GB_cuda.hpp"

#undef  GB_FREE_ALL
#define GB_FREE_ALL ;

GrB_Info GB_cuda_memcpy
(
    void *dest,                 // destination
    const int dest_arena,       // destination arena, or -1 if not known
    const void *src,            // source
    const int src_arena,        // src arena, or -1 if not known
    size_t n                    // # of bytes to copy
)
{

    GrB_Info info ;
    if (n == 0) return (GrB_SUCCESS) ;

    //--------------------------------------------------------------------------
    // determine the src and dest GPU, and pick the device to do the cudaMemcpy
    //--------------------------------------------------------------------------

    int dest_device = dest_arena - GxB_NARENAS ;
    int src_device  = src_arena  - GxB_NARENAS ;
    int dev = (dest_device >= 0) ? dest_device : src_device ;
    if (dev < 0) return (GrB_INVALID_VALUE) ;

    //--------------------------------------------------------------------------
    // burble what we're doing
    //--------------------------------------------------------------------------

    if (GB_Global_burble_get ( ))
    {
        double mbytes = ((double) n) / (1024*1024) ;
        GBURBLE ("(cudaMemcpy: %.3f MB, using GPU %d, ", mbytes, dev) ;
        if (dest_device < 0)
        {
            GBURBLE ("dest: CPU, ") ;
        }
        else
        {
            GBURBLE ("dest: GPU %d, ", dest_device) ;
        }
        if (src_device < 0)
        {
            GBURBLE ("src: CPU) ") ;
        }
        else
        {
            GBURBLE ("src: GPU %d) ", src_device) ;
        }
    }

    //--------------------------------------------------------------------------
    // copy the memory using the device dev
    //--------------------------------------------------------------------------

    CUDA_OK (cudaSetDevice (dev)) ;
    CUDA_OK (cudaMemcpy (dest, src, n, cudaMemcpyDefault)) ;
    return (GrB_SUCCESS) ;
}

