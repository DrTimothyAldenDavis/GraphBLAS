//------------------------------------------------------------------------------
// GB_cuda_emult_jit: JIT kernel for eWiseMult
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "emult/GB_cuda_emult.hpp"

extern "C"
{
    typedef GB_JIT_CUDA_KERNEL_EWISE_SPARSE_PROTO ((*GB_jit_dl_function)) ;
}

GrB_Info GB_cuda_emult_jit
(
    // output:
    GrB_Matrix C,
    // input:
    const bool C_iso,
    const GrB_Matrix A,
    const GrB_Matrix B,
    const void *theta,
    const GrB_BinaryOp binaryop,
    const bool flipij,
    const bool use_vssp,
    // CUDA stream and launch parameters:
    int device,
    cudaStream_t stream,
    int32_t gridsz
)
{

    //--------------------------------------------------------------------------
    // encodify the problem
    //--------------------------------------------------------------------------

    GB_jit_encoding encoding ;
    char *suffix ;
    uint64_t hash = GB_encodify_ewise (&encoding, &suffix,
        GB_JIT_CUDA_KERNEL_EMULT_SPARSE,
        /* C_iso: */ C_iso, /* C_in_iso: */ false,
        /* C_sparsity: */ GxB_HYPERSPARSE,
        C->type, C->p_is_32, C->j_is_32, C->i_is_32,
        /* M: */ NULL, /* Mask_struct: */ false, /* Mask_comp: */ false,
        binaryop, /* flipij: */ flipij, /* flipxy: */ false, A, B) ;

    //--------------------------------------------------------------------------
    // get the kernel function pointer, loading or compiling it if needed
    //--------------------------------------------------------------------------

    // FIXME: use another *_jit wrapper; no logical like this should appear
    // in a *_jit method.

    // use the binary-search (vssp) kernel when nnz(B) >> nnz(A), else merge
    const char *kname = use_vssp ? "cuda_ewise_vssp" : "cuda_ewise_sparse" ;

    void *dl_function ;
    GrB_Info info = GB_jitifyer_load (&dl_function,
        GB_jit_ewise_family, kname,
        hash, &encoding, suffix, NULL, NULL,
        (GB_Operator) binaryop, C->type, A->type, B->type) ;
    if (info != GrB_SUCCESS) return (info) ;

    //--------------------------------------------------------------------------
    // call the jit kernel and return result
    //--------------------------------------------------------------------------

    GB_jit_dl_function GB_jit_kernel = (GB_jit_dl_function) dl_function ;
    return (GB_jit_kernel (C, A, B, NULL, NULL, theta,
        device, stream, gridsz, &GB_callback)) ;
}

