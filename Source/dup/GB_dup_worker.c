//------------------------------------------------------------------------------
// GB_dup_worker: make a deep copy of a matrix
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// C = A, making a deep copy.  The header for C may already exist.

// if numeric is false, C->x is allocated but not initialized.

// If *Chandle is not NULL on input, the header is reused.

// The input matrix A can include any pending work (pending tuples, zombies,
// or jumbled).  The pending work is copied into the output matrix C.  It is
// not finished.  This case is only supported if numeric is true.

// The p/j/i integers can differ from A.

// This method fully exploits CUDA, via the CUDA kernels for GB_memcpy,
// GB_cast_int, and GB_cast_matrix.

#define GB_FREE_ALL                                     \
    GB_FREE_MEMORY (&C_user_name, C_user_name_mem) ;    \
    GB_phybix_free (C) ;                                \
    if (!preexisting_header)                            \
    {                                                   \
        GB_Matrix_free (Chandle) ;                      \
    }

#include "GB.h"
#include "get_set/GB_get_set.h"
#include "pending/GB_Pending.h"

GrB_Info GB_dup_worker      // make an exact copy of a matrix
(
    GrB_Matrix *Chandle,    // output matrix, NULL or existing
    const bool C_iso,       // if true, construct C as iso
    const GrB_Matrix A,     // input matrix to copy
    const bool numeric,     // if true, duplicate the numeric values; if A is
                            // iso, only the first entry is copied, regardless
                            // of C_iso on input
    const GrB_Type ctype,   // type of C, if numeric is false
    const bool Cp_is_32,    // type of C->p
    const bool Cj_is_32,    // type of C->h and C->Y
    const bool Ci_is_32,    // type of C->i
    const GB_dup_controls controls, // where the controls of C come from
    const int header_arena,
    const int data_arena,
    GB_Werk Werk
)
{

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    GrB_Info info ;
    char *C_user_name = NULL ;
    uint64_t C_user_name_mem = 0 ;
    ASSERT_MATRIX_OK (A, "A to duplicate", GB0) ;
    ASSERT (Chandle != NULL) ;
    GrB_Matrix C = (*Chandle) ;
    bool preexisting_header = (C != NULL) ;
    ASSERT (GB_PENDING_OK (A)) ;
    ASSERT (GB_JUMBLED_OK (A)) ;
    ASSERT (GB_ZOMBIES_OK (A)) ;
    GB_OK (GB_check_arena (header_arena)) ;
    GB_OK (GB_check_arena (data_arena)) ;

    uint64_t mem = GB_mem (data_arena, 0) ;

    //--------------------------------------------------------------------------
    // determine the number of threads to use
    //--------------------------------------------------------------------------

    int nthreads_max = GB_Context_nthreads_max ( ) ;

    //--------------------------------------------------------------------------
    // get A and C
    //--------------------------------------------------------------------------

    int64_t anz = GB_nnz_held (A) ;
    int64_t anvec = A->nvec ;
    int64_t anvals = A->nvals ;
    int64_t anvec_nonempty = GB_nvec_nonempty_update (A) ;
    GrB_Type atype = A->type ;
    GB_Pending A_Pending = A->Pending ;
    int64_t vlen = A->vlen ;
    int64_t vdim = A->vdim ;

    // default controls for the output matrix C
    int Cp_control = 0 ;
    int Cj_control = 0 ;
    int Ci_control = 0 ;
    int C_sparsity_control = GxB_AUTO_SPARSITY ;
    bool C_no_hyper_hash = false ;
    float C_bitmap_switch = GB_Global_bitmap_switch_matrix_get (vlen, vdim) ;
    float C_hyper_switch = GB_Global_hyper_switch_get ( ) ;

    if (controls == GB_DUP_CONTROLS_FROM_A)
    { 
        // copy the controls from A to C
        Cp_control = A->p_control ;
        Cj_control = A->j_control ;
        Ci_control = A->i_control ;
        C_sparsity_control = A->sparsity_control ;
        C_no_hyper_hash = A->no_hyper_hash ;
        C_bitmap_switch = A->bitmap_switch ;
        C_hyper_switch = A->hyper_switch ;
        // copy the name from A
        if (A->user_name != NULL)
        {
            C_user_name_mem = mem ;
            GB_OK (GB_user_name_set (&C_user_name, &C_user_name_mem,
                A->user_name, false, header_arena)) ;
        }
    }
    else if (controls == GB_DUP_CONTROLS_KEEP_C)
    { 
        // save the C control settings, and restore them below 
        ASSERT (C != NULL) ;
        Cp_control = C->p_control ;
        Cj_control = C->j_control ;
        Ci_control = C->i_control ;
        C_sparsity_control = C->sparsity_control ;
        C_no_hyper_hash = C->no_hyper_hash ;
        C_bitmap_switch = C->bitmap_switch ;
        C_hyper_switch = C->hyper_switch ;
        // save the existing name of C
        C_user_name = C->user_name ;
        C_user_name_mem = C->user_name_mem ;
        C->user_name = NULL ;
        C->user_name_mem = 0 ;
    }
    else
    { 
        // GB_DUP_CONTROLS_DEFAULT: use the default controls.  C is NULL, or a
        // new header from GB_matrix_header_new whose controls are all zero
        // and must not be used.
        ASSERT (controls == GB_DUP_CONTROLS_DEFAULT) ;
        ASSERT (C == NULL || C->user_name == NULL) ;
    }

    //--------------------------------------------------------------------------
    // create C
    //--------------------------------------------------------------------------

    // C has the exact same sparsity structure and as A, but can have different
    // pji integer sizes.  A new header for C is allocated if (*Chandle) is
    // NULL on input, or the existing header is used if (*Chandle) is not NULL
    // on input.
    GB_OK (GB_new_bix (Chandle, // can be new or existing header
        numeric ? atype : ctype, vlen, vdim, GB_ph_malloc, A->is_csc,
        GB_sparsity (A), false, C_hyper_switch, A->plen, anz, true, C_iso,
        Cp_is_32, Cj_is_32, Ci_is_32, header_arena, data_arena)) ;
    C = (*Chandle) ;

    //--------------------------------------------------------------------------
    // allocate the pending tuples, if present
    //--------------------------------------------------------------------------

    if (A_Pending != NULL && numeric)
    { 
        // A has pending tuples; allocate space for them in C.  This case is
        // only supported if numeric is true.
        ASSERT (C_iso == A->iso) ;
        if (!GB_Pending_alloc (C, A->iso, A_Pending->type, A_Pending->op,
            A_Pending->nmax))
        {
            // out of memory
            GB_FREE_ALL ;
            return (GrB_OUT_OF_MEMORY) ;
        }
    }

    //--------------------------------------------------------------------------
    // copy the A->Y hyper hash into C, if present
    //--------------------------------------------------------------------------

    ASSERT (C->Y == NULL) ;
    if (A->Y != NULL)
    { 
        GB_MATRIX_WAIT (A->Y) ;
        GrB_Type cytype = (C->j_is_32) ? GrB_UINT32 : GrB_UINT64 ;
        // create C->Y but just allocate C->Y->x
        GB_OK (GB_dup_worker (&(C->Y), /* Y is not iso: */ false, A->Y,
            /* numeric: */ false, cytype, C->j_is_32, C->j_is_32, C->j_is_32,
            GB_DUP_CONTROLS_DEFAULT, data_arena, data_arena, Werk)) ;
        // typecast A->Y->x into C->Y->x
        GB_OK (GB_cast_matrix (C->Y, A->Y)) ;
    }

    //--------------------------------------------------------------------------
    // copy the A->[phbix] contents of A into C
    //--------------------------------------------------------------------------

    C->nvec = anvec ;
    GB_nvec_nonempty_set (C, anvec_nonempty) ;
    C->nvals = anvals ;
    C->jumbled = A->jumbled ;       // C is jumbled if A is jumbled
    C->nzombies = A->nzombies ;     // zombies can be duplicated

    size_t psize = A->p_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
    size_t jsize = A->j_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
    size_t isize = A->i_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;

    GB_Type_code cpcode = (C->p_is_32) ? GB_UINT32_code : GB_UINT64_code ;
    GB_Type_code apcode = (A->p_is_32) ? GB_UINT32_code : GB_UINT64_code ;
    GB_Type_code cjcode = (C->j_is_32) ? GB_UINT32_code : GB_UINT64_code ;
    GB_Type_code ajcode = (A->j_is_32) ? GB_UINT32_code : GB_UINT64_code ;
    GB_Type_code cicode = (C->i_is_32) ? GB_INT32_code  : GB_INT64_code ;
    GB_Type_code aicode = (A->i_is_32) ? GB_INT32_code  : GB_INT64_code ;

    if (A->p != NULL)
    { 
        GB_cast_int (C->p, cpcode, GB_arena (C->p_mem),
                     A->p, apcode, GB_arena (A->p_mem),
                     anvec+1, nthreads_max) ;
    }
    if (A->h != NULL)
    { 
        GB_cast_int (C->h, cjcode, GB_arena (C->h_mem),
                     A->h, ajcode, GB_arena (A->h_mem),
                     anvec, nthreads_max) ;
    }
    if (A->b != NULL)
    { 
        GB_memcpy (C->b, GB_arena (C->b_mem), A->b, GB_arena (A->b_mem),
            anz * sizeof (int8_t), nthreads_max) ;
    }
    if (A->i != NULL)
    { 
        GB_cast_int (C->i, cicode, GB_arena (C->i_mem),
                     A->i, aicode, GB_arena (A->i_mem),
                     anz, nthreads_max) ;
    }
    if (numeric)
    { 
        ASSERT (C_iso == A->iso) ;
        ASSERT (C->type == A->type) ;
        GB_memcpy (C->x, GB_arena (C->x_mem), A->x, GB_arena (A->x_mem),
            (A->iso ? 1:anz) * atype->size, nthreads_max) ;
    }

    //--------------------------------------------------------------------------
    // copy the pending tuples
    //--------------------------------------------------------------------------

    if (A_Pending != NULL && numeric)
    { 
        GB_Pending C_Pending = C->Pending ;
        int64_t n = A_Pending->n ;
        bool is_matrix = (vdim > 1) ;
        size_t jsize = (A->j_is_32) ? sizeof (uint32_t) : sizeof (uint64_t) ;
        size_t isize = (A->i_is_32) ? sizeof (uint32_t) : sizeof (uint64_t) ;
        size_t xsize = A_Pending->size ;
        GB_cast_int (C_Pending->i, cicode, GB_arena (C_Pending->i_mem),
                     A_Pending->i, aicode, GB_arena (A_Pending->i_mem),
                     n, nthreads_max) ;
        if (is_matrix)
        { 
            GB_cast_int (C_Pending->j, cjcode, GB_arena (C_Pending->j_mem),
                         A_Pending->j, ajcode, GB_arena (A_Pending->j_mem),
                         n, nthreads_max) ;
        }
        if (!A->iso)
        { 
            GB_memcpy (C_Pending->x, GB_arena (C_Pending->x_mem),
                A_Pending->x, GB_arena (A_Pending->x_mem),
                n * xsize, nthreads_max) ;
        }
        C_Pending->n = n ;
        C_Pending->sorted = A_Pending->sorted ;
    }

    //--------------------------------------------------------------------------
    // C->p and C->h are now initialized
    //--------------------------------------------------------------------------

    C->magic = GB_MAGIC ;

    //--------------------------------------------------------------------------
    // set the user_name of C
    //--------------------------------------------------------------------------

    C->user_name = C_user_name ;
    C->user_name_mem = C_user_name_mem ;
    C_user_name = NULL ; C_user_name_mem = 0 ;

    //--------------------------------------------------------------------------
    // copy the controls
    //--------------------------------------------------------------------------

    C->p_control = Cp_control ;
    C->j_control = Cj_control ;
    C->i_control = Ci_control ;
    C->sparsity_control = C_sparsity_control ;
    C->no_hyper_hash = C_no_hyper_hash ;
    C->bitmap_switch = C_bitmap_switch ;
    C->hyper_switch = C_hyper_switch ;

    //--------------------------------------------------------------------------
    // return the result
    //--------------------------------------------------------------------------

    #ifdef GB_DEBUG
    if (numeric) ASSERT_MATRIX_OK (C, "C duplicate of A", GB0) ;
    #endif
    return (GrB_SUCCESS) ;
}

