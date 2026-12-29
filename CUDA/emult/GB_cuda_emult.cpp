//------------------------------------------------------------------------------
// CUDA/emult/GB_cuda_emult: C<M>=emult(A, op, B)
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#undef  GB_FREE_WORKSPACE
#define GB_FREE_WORKSPACE                                   \
{                                                           \
    GB_FREE_MEMORY (&theta, theta_mem) ;                    \
    GB_Matrix_free (&A2) ;                                  \
    GB_Matrix_free (&B2) ;                                  \
    GB_cuda_stream_pool_release (&stream) ;                 \
}

#undef  GB_FREE_ALL
#define GB_FREE_ALL                                         \
{                                                           \
    GB_FREE_WORKSPACE ;                                     \
    GB_phybix_free (C) ;                                    \
}

#include "emult/GB_cuda_emult.hpp"
#include "mask/GB_cuda_mask.hpp"

GrB_Info GB_cuda_emult
(
    // output:
    GrB_Matrix C,               // existing header with no content
    // inputs:
    const GrB_Type ctype,       // type of C
    const bool C_is_csc,        // true if C is held by column, false if by row
    const GrB_Matrix M,         // input mask matrix
    const bool Mask_struct,     // if true, mask is structural
    const bool Mask_comp,       // if true, mask is complemented
    const GrB_Matrix A,
    const GrB_Matrix B,
    const GrB_BinaryOp op,      // operator that defines C=A+B
    const bool flipij,          // true if i and j are reversed in the op
    const int C_pji_controls [3],
    const int device            // device to use
)
{

    //--------------------------------------------------------------------------
    // get inputs
    //--------------------------------------------------------------------------

    GrB_Info info ;
    cudaStream_t stream = nullptr ;
    GrB_Matrix A2 = NULL, B2 = NULL ;

    int data_arena = C->data_arena ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    void *theta = NULL ; uint64_t theta_mem        = mem ;

    CUDA_OK (cudaSetDevice (device)) ;
    GB_OK (GB_cuda_stream_pool_acquire (device, &stream)) ;
    GB_OK (GB_wait_arenas (A)) ;
    GB_OK (GB_wait_arenas (B)) ;

    //--------------------------------------------------------------------------
    // copy theta scalar for the GPU, for index binary ops only
    //--------------------------------------------------------------------------

    if (op->theta != NULL)
    {
        theta = GB_MALLOC_MEMORY (1, op->theta_type->size , &theta_mem) ;
        if (theta == NULL)
        {
            // out of memory
            GB_FREE_ALL ;
            return (GrB_OUT_OF_MEMORY) ;
        }
        memcpy (theta, op->theta, op->theta_type->size) ;
    }

    //--------------------------------------------------------------------------
    // check if C is iso and compute its iso value if it is
    //--------------------------------------------------------------------------

    size_t csize = ctype->size ;
    GB_void cscalar [GB_VLA(csize)] ;
    bool C_iso = GB_emult_iso (cscalar, ctype, A, B, op) ;

    //--------------------------------------------------------------------------
    // define the header of C
    //--------------------------------------------------------------------------

    uint64_t anz = GB_nnz_held (A) ;
    uint64_t bnz = GB_nnz_held (B) ;
    uint64_t cnz = GB_IMIN (anz, bnz) ;            // upper bound of nvals (C)
    cnz = GB_IMAX (cnz, 1) ;

    bool Cp_is_32, Cj_is_32, Ci_is_32 ;
    GB_determine_pji_is_32 (&Cp_is_32, &Cj_is_32, &Ci_is_32,
        GxB_HYPERSPARSE, cnz, A->vlen, A->vdim, C_pji_controls) ;

    // initialize the header of C, with no phybix content,
    // and initialize the type and dimension of C.
    info = GB_new (&C, // hyper, existing header
        ctype, A->vlen, A->vdim, GB_ph_null, C_is_csc,
        GxB_HYPERSPARSE, GB_Global_hyper_switch_get ( ), 0,
        Cp_is_32, Cj_is_32, Ci_is_32, data_arena, data_arena) ;
    ASSERT (info == GrB_SUCCESS) ;

    //--------------------------------------------------------------------------
    // C=emult(A,op,B) on CUDA, in the JIT
    //--------------------------------------------------------------------------

    int32_t number_of_sms = GB_Global_gpu_sm_get (device) ;

    //--------------------------------------------------------------------------
    // prefetch A and B to the GPU so the kernel runs on resident pages
    //--------------------------------------------------------------------------

    // The kernel reads each operand's pointers, (hyper) structure, hyper-hash,
    // indices and values; prefetch all components (NULLs are skipped).  On the
    // kernel's own stream, so it is ordered before the phase launches.
    GB_OK (GB_cuda_matrix_prefetch (A, GB_PREFETCH_PHYBIX, device, stream)) ;
    GB_OK (GB_cuda_matrix_prefetch (B, GB_PREFETCH_PHYBIX, device, stream)) ;

    // When B is far denser than A, the very-sparse (vssp) kernel scans A
    // and binary-searches B, which is much faster than merging all of A
    // and B.  The crossover ratio mirrors the CPU emult (GB_emult_08bcd
    // uses 32).  If nnz (A) >> nnz (B), then the vssp method is used but
    // with A and B flipped.

    bool use_vssp = (bnz > 32 * anz) ;
    bool use_vssp_flipped = (anz > 32 * bnz) ;

    if (M == NULL)
    {

        //----------------------------------------------------------------------
        // C = A.*B
        //----------------------------------------------------------------------

        // size the grid, then cap at 256 blocks per SM.  vssp is latency-bound,
        // so size it by the work (anz); merge is sized by the output (cnz).
        int64_t raw_gridsz ;
        bool flipxy = false ;

        if (use_vssp)
        { 
//          printf ("\n==== vssp, not flipped\n") ;
            raw_gridsz = GB_ICEIL (anz, /* FIXME: make this a #define: */ 64) ;
        }
        else if (use_vssp_flipped)
        { 
//          printf ("\n==== vssp, flipped\n") ;
            raw_gridsz = GB_ICEIL (bnz, /* FIXME: make this a #define: */ 64) ;
            flipxy = true ;
        }
        else
        { 
            raw_gridsz = GB_ICEIL (cnz, GB_CUDA_ADD_CHUNKSIZE0) ;
        }

        int32_t gridsz = std::min (raw_gridsz, (int64_t) (number_of_sms * 256));
        gridsz = std::max (gridsz, 1) ;

        GBURBLE ("(cuda emult, device %d, sms: %d, gridsz: %d, %s) ", device,
            number_of_sms, gridsz,
            use_vssp ? "vssp" : (use_vssp_flipped ? "vssp flipped " : "merge"));

        if (use_vssp)
        { 
            // A has far fewer entries than B; use the vssp kernel
            GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, A, B, theta, op, flipij,
                false, device, stream, gridsz)) ;
        }
        else if (use_vssp_flipped)
        { 
            // B has far fewer entries than A; use the vssp kernel but with
            // A and B flipped
//          printf ("\n==== call vssp, flipped\n") ;
            GrB_BinaryOp op2 = GB_flip_binop (op, true, &flipxy) ;
//          GB_OK (GB_BinaryOp_check (op2, "op flipped", 5, NULL)) ;
            GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, B, A, theta, op2, flipij,
                flipxy, device, stream, gridsz)) ;
        }
        else
        { 
            // use the merge-style ewise kernel
            GB_OK (GB_cuda_emult_jit (C, C_iso, A, B, theta, op, flipij,
                device, stream, gridsz)) ;
        }

    }
    else
    {

        //----------------------------------------------------------------------
        // C<M> = A.*B or C<!M> = A.*B
        //----------------------------------------------------------------------

        // If the mask is not complemented, and all entries of M are true,
        // and M is much sparser than both A and B, then M can drive the
        // computation: scan M and binary-search A and B.
        int64_t mnz = GB_nnz_held (M) ;
        bool M_all_true = Mask_struct ;
        if (!Mask_struct && M->iso)
        {
            // a valued iso mask: check if its iso value is nonzero
            const uint8_t *Mx = (const uint8_t *) M->x ;
            for (size_t k = 0 ; k < M->type->size && !M_all_true ; k++)
            {
                M_all_true = (Mx [k] != 0) ;
            }
        }
        bool use_mdrive = (!Mask_comp && M_all_true &&
            (GB_IMIN (anz, bnz) > 32 * mnz)) ;

        GB_OK (GB_cuda_matrix_prefetch (M, GB_PREFETCH_PHYBIX, device,
            stream)) ;

        if (use_mdrive)
        {

            //------------------------------------------------------------------
            // T = M.*S, then C = T.*L, where S is the sparser of A and B
            //------------------------------------------------------------------

            // The pattern of C is (M intersect S intersect L).  Step 1 scans
            // M and binary-searches S, with the SECOND operator, so T has
            // the pattern of M intersect S and the values of S.  The values
            // of M are not used, so M must be structural, or iso and true.
            // Then nnz (T) <= nnz (M), and step 2 scans T and searches L.

            bool S_is_A = (anz <= bnz) ;
            GrB_Matrix S = S_is_A ? A : B ;
            GrB_Matrix L = S_is_A ? B : A ;

            // T has the type and integer sizes of S.  The variable A2 holds
            // T, so that GB_FREE_WORKSPACE frees it.
            GB_OK (GB_new (&A2, // hyper, new header
                S->type, S->vlen, S->vdim, GB_ph_null, S->is_csc,
                GxB_HYPERSPARSE, GB_Global_hyper_switch_get ( ), 0,
                S->p_is_32, S->j_is_32, S->i_is_32, data_arena, data_arena)) ;

            GBURBLE ("(cuda masked emult, T=M.*%s: vssp, C=T.*%s: vssp) ",
                S_is_A ? "A" : "B", S_is_A ? "B" : "A") ;

            //------------------------------------------------------------------
            // step 1: T = M.*S, with the vssp kernel
            //------------------------------------------------------------------

            struct GB_BinaryOp_opaque op_header ;
            GrB_BinaryOp second = GB_binop_second (S->type, &op_header) ;
            ASSERT_BINARYOP_OK (second, "second_stype for T=M.*S", GB0) ;

            // T is iso if S is iso; the kernel does not write its iso value
            size_t ssize = S->type->size ;
            GB_void tscalar [GB_VLA(ssize)] ;
            bool T_iso = GB_emult_iso (tscalar, S->type, M, S, second) ;

            int64_t raw_gridsz = GB_ICEIL (mnz, 64) ;
            int32_t gridsz = std::min (raw_gridsz,
                (int64_t) (number_of_sms * 256)) ;
            gridsz = std::max (gridsz, 1) ;

            GB_OK (GB_cuda_emult_vssp_jit (A2, T_iso, M, S, NULL, second,
                false, false, device, stream, gridsz)) ;

            if (T_iso)
            {
                memcpy (A2->x, tscalar, ssize) ;
            }

            //------------------------------------------------------------------
            // step 2: C = T.*L, with the vssp kernel
            //------------------------------------------------------------------

            raw_gridsz = GB_ICEIL (A2->nvals, 64) ;
            gridsz = std::min (raw_gridsz, (int64_t) (number_of_sms * 256)) ;
            gridsz = std::max (gridsz, 1) ;

            if (S_is_A)
            {
                // T comes from A: C = T.*B
                GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, A2, L, theta, op,
                    flipij, false, device, stream, gridsz)) ;
            }
            else
            {
                // T comes from B: C = A.*T, computed as T.*A with the
                // operator flipped
                bool flipxy = true ;
                GrB_BinaryOp op2 = GB_flip_binop (op, true, &flipxy) ;
                GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, A2, L, theta, op2,
                    flipij, flipxy, device, stream, gridsz)) ;
            }

            #ifdef GB_DEBUG
            if (mnz < 1000)
            {
                ASSERT_MATRIX_OK (A2, "T output from M.*S", GB0) ;
                ASSERT_MATRIX_OK (C, "C output", GB0) ;
            }
            #endif
        }
        else if (use_vssp || use_vssp_flipped)
        {

            //------------------------------------------------------------------
            // T<#M> = S, then C = T.*L, where S is the sparser of A and B
            //------------------------------------------------------------------

            // The pattern of C is (A intersect B intersect M), or
            // (A intersect B) minus M if the mask is complemented, so the
            // mask is applied to only one operand: the sparser one, S.  Then
            // nnz (T) <= nnz (S), and C = T.*L also uses the vssp kernel.

            GrB_Matrix S = use_vssp ? A : B ;
            GrB_Matrix L = use_vssp ? B : A ;
            int64_t snz = use_vssp ? anz : bnz ;
            bool vssp_mask = (mnz > 32 * snz) ;

            // T has the type and integer sizes of S.  The variable A2 holds
            // T, so that GB_FREE_WORKSPACE frees it.
            GB_OK (GB_new (&A2, // hyper, new header
                S->type, S->vlen, S->vdim, GB_ph_null, S->is_csc,
                GxB_HYPERSPARSE, GB_Global_hyper_switch_get ( ), 0,
                S->p_is_32, S->j_is_32, S->i_is_32, data_arena, data_arena)) ;

            //------------------------------------------------------------------
            // step 1: T<#M> = S, with the vssp or merge mask kernel
            //------------------------------------------------------------------

            int64_t raw_gridsz = vssp_mask ? GB_ICEIL (snz, 64) :
                GB_ICEIL (cnz, GB_CUDA_ADD_CHUNKSIZE0) ;
            int32_t gridsz = std::min (raw_gridsz,
                (int64_t) (number_of_sms * 256)) ;
            gridsz = std::max (gridsz, 1) ;

            GBURBLE ("(cuda masked emult, Mask comp: %d, T<M>=%s: %s, "
                "C=T.*%s: vssp) ", Mask_comp, use_vssp ? "A" : "B",
                vssp_mask ? "vssp" : "merge", use_vssp ? "B" : "A") ;

            struct GB_BinaryOp_opaque op_header ;
            GrB_BinaryOp first = GB_binop_first (S->type, &op_header) ;
            ASSERT_BINARYOP_OK (first, "first_stype for T<*M>=S", GB0) ;

            if (vssp_mask)
            {
                GB_OK (GB_cuda_mask_assign_vssp_jit (A2, S, M, Mask_struct,
                    Mask_comp, first, device, stream, gridsz)) ;
            }
            else
            {
                GB_OK (GB_cuda_mask_assign_jit (A2, S, M, Mask_struct,
                    Mask_comp, first, device, stream, gridsz)) ;
            }

            // the mask kernels do not write the iso value of T
            if (A2->iso)
            {
                memcpy (A2->x, S->x, S->type->size) ;
            }

            //------------------------------------------------------------------
            // step 2: C = T.*L, with the vssp kernel
            //------------------------------------------------------------------

            // the mask kernel sets T->nvals on the host after its last sync
            raw_gridsz = GB_ICEIL (A2->nvals, 64) ;
            gridsz = std::min (raw_gridsz, (int64_t) (number_of_sms * 256)) ;
            gridsz = std::max (gridsz, 1) ;

            if (use_vssp)
            {
                // T comes from A: C = T.*B
                GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, A2, L, theta, op,
                    flipij, false, device, stream, gridsz)) ;
            }
            else
            {
                // T comes from B: C = A.*T, computed as T.*A with the
                // operator flipped
                bool flipxy = true ;
                GrB_BinaryOp op2 = GB_flip_binop (op, true, &flipxy) ;
                GB_OK (GB_cuda_emult_vssp_jit (C, C_iso, A2, L, theta, op2,
                    flipij, flipxy, device, stream, gridsz)) ;
            }

            #ifdef GB_DEBUG
            if (cnz < 1000)
            {
                ASSERT_MATRIX_OK (A2, "T output from masking", GB0) ;
                ASSERT_MATRIX_OK (C, "C output", GB0) ;
            }
            #endif
        }
        else
        {

            //------------------------------------------------------------------
            // A2<#M> = A, B2<#M> = B, then C = A2.*B2, with the merge kernels
            //------------------------------------------------------------------

            // FIXME: add an option for computing T = A.*B ; C<M> = T, instead,
            // depending on nvals of A, B and M

            // the merge kernels are sized by the output (cnz), capped at 256
            // blocks per SM.
            int64_t raw_gridsz = GB_ICEIL (cnz, GB_CUDA_ADD_CHUNKSIZE0) ;
            int32_t gridsz = std::min (raw_gridsz,
                (int64_t) (number_of_sms * 256)) ;
            gridsz = std::max (gridsz, 1) ;

            GBURBLE ("(cuda masked emult, Mask comp: %d) ", Mask_comp) ;

            GB_OK (GB_new (&A2, // hyper, new header
                A->type, A->vlen, A->vdim, GB_ph_null, A->is_csc,
                GxB_HYPERSPARSE, GB_Global_hyper_switch_get ( ), 0,
                A->p_is_32, A->j_is_32, A->i_is_32, data_arena, data_arena)) ;

            GB_OK (GB_new (&B2, // hyper, new header
                B->type, B->vlen, B->vdim, GB_ph_null, B->is_csc,
                GxB_HYPERSPARSE, GB_Global_hyper_switch_get ( ), 0,
                B->p_is_32, B->j_is_32, B->i_is_32, data_arena, data_arena)) ;

            // A2 <#M> = A
//      printf ("\nCUDA A2<%dM>=A:, structural: %d\n", Mask_comp, Mask_struct) ;
            struct GB_BinaryOp_opaque op_header ;
            GrB_BinaryOp first = GB_binop_first (A->type, &op_header) ;
            ASSERT_BINARYOP_OK (first, "first_atype for A2<*M>=A", GB0) ;
            GB_OK (GB_cuda_mask_assign_jit (A2, A, M, Mask_struct, Mask_comp,
                first, device, stream, gridsz)) ;

            // the mask kernel does not write the iso value of A2
            if (A2->iso)
            {
                memcpy (A2->x, A->x, A->type->size) ;
            }

            #ifdef GB_DEBUG
            if (cnz < 1000)
            {
                ASSERT_MATRIX_OK (A, "A input for masking", GB0) ;
                ASSERT_MATRIX_OK (M, "M for masking", GB0) ;
                ASSERT_MATRIX_OK (A2, "A2 output from masking", GB0) ;
            }
            #endif

            // B2 <#M> = A
//      printf ("\nCUDA B2<%dM>=B:, structural: %d\n", Mask_comp, Mask_struct) ;
            first = GB_binop_first (B->type, &op_header) ;
            ASSERT_BINARYOP_OK (first, "first_btype for B2<*M>=B", GB0) ;
            GB_OK (GB_cuda_mask_assign_jit (B2, B, M, Mask_struct, Mask_comp,
                first, device, stream, gridsz)) ;

            // the mask kernel does not write the iso value of B2
            if (B2->iso)
            {
                memcpy (B2->x, B->x, B->type->size) ;
            }

            #ifdef GB_DEBUG
            if (cnz < 1000)
            {
                ASSERT_MATRIX_OK (B, "A input for masking", GB0) ;
                ASSERT_MATRIX_OK (M, "M for masking", GB0) ;
                ASSERT_MATRIX_OK (B2, "A2 output from masking", GB0) ;
            }
            #endif

            // C = A2 .* B2
//      printf ("\nCUDA C=A2.*B2\n") ;
            GB_OK (GB_cuda_emult_jit (C, C_iso, A2, B2, theta, op, flipij,
                device, stream, gridsz)) ;
//      printf ("\nCUDA C=A2.*B2 done\n") ;

            #ifdef GB_DEBUG
            if (cnz < 1000)
            {
                ASSERT_MATRIX_OK (C, "C output", GB0) ;
            }
            #endif
        }

    }

    //--------------------------------------------------------------------------
    // set the iso value if C is iso
    //--------------------------------------------------------------------------

    if (C_iso)
    {
        GB_BURBLE_MATRIX (C, "(iso emult) ") ;
        memcpy (C->x, cscalar, csize) ;
    }

    //--------------------------------------------------------------------------
    // return C to the host
    //--------------------------------------------------------------------------

    // Done unconditionally, for simplicity.  In the default (multi-phase) path
    // C has no zombies, so it moves to the host once.  In the one-pass zombie
    // path C may still hold zombies here: this prefetch moves it to the host,
    // and a later GrB_wait pulls it back to the GPU to strip them via a select.
    GB_OK (GB_cuda_matrix_prefetch (C, GB_PREFETCH_PHYBIX,
        cudaCpuDeviceId, stream)) ;

    //--------------------------------------------------------------------------
    // free workspace and return result
    //--------------------------------------------------------------------------

    GB_FREE_WORKSPACE ;
    return (GrB_SUCCESS) ;
}

