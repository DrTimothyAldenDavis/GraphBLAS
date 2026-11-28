//------------------------------------------------------------------------------
// GB_transplant: replace contents of one matrix with another
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Transplant A into C, and then free A.  If any part of A is shallow, or if A
// must be typecasted, a deep copy is made into C.  Prior content of C is
// ignored.  Then A is freed, except for any shallow components of A which are
// left untouched (after unlinking them from A).  The resulting matrix C is not
// shallow.  This function is not user-callable.  The new type of C (ctype)
// must be compatible with A->type.  The pji integer sizes are unchanged.

// C->hyper_switch, C->bitmap_switch, C->sparsity_control, C->header_mem,
// C->user_name, C->user_name_mem, C->p_control, C->j_control, and
// C->i_control are not modified by the transplant.

// This method fully exploits CUDA, via GB_memcpy, GB_cast_matrix, GB_cast_int,
// and GB_dup.  FIXME: GB_XALLOC_MEMORY can use the CPU on a GPU arena; need
// GB_memset instead.  Fix it in GB_xalloc_memory.

#define GB_FREE_ALL                 \
{                                   \
    GB_phybix_free (C) ;            \
    GB_Matrix_free (Ahandle) ;      \
}

#include "GB.h"

GrB_Info GB_transplant          // transplant one matrix into another
(
    GrB_Matrix C,               // output matrix to overwrite with A
    const GrB_Type ctype,       // new type of C
    GrB_Matrix *Ahandle,        // input matrix to copy from and free
    GB_Werk Werk
)
{

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    GrB_Info info ;
    ASSERT (Ahandle != NULL) ;
    GrB_Matrix A = *Ahandle ;
    ASSERT (!GB_any_aliased (C, A)) ;

    ASSERT_MATRIX_OK (A, "A before transplant", GB0) ;
    ASSERT (GB_ZOMBIES_OK (A)) ;    // zombies in A transplanted into C
    ASSERT (GB_JUMBLED_OK (A)) ;    // if A is jumbled, then C is jumbled
    ASSERT (GB_PENDING_OK (A)) ;    // pending tuples in A transplanted into C,
                                    // unless the integer sizes must change

    // C is about to be cleared, any pending work is OK
    ASSERT (C != NULL) ;
    ASSERT_TYPE_OK (ctype, "new type for C", GB0) ;
    ASSERT (GB_PENDING_OK (C)) ;
    ASSERT (GB_ZOMBIES_OK (C)) ;
    ASSERT (GB_JUMBLED_OK (C)) ;

    int data_arena = C->data_arena ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    // the ctype and A->type must be compatible.  C->type is ignored
    ASSERT (GB_Type_compatible (ctype, A->type)) ;

    int64_t avdim = A->vdim ;
    int64_t avlen = A->vlen ;
    const bool A_iso = A->iso ;

    //--------------------------------------------------------------------------
    // determine integer sizes of C
    //--------------------------------------------------------------------------

    int64_t anz = GB_nnz_held (A) ;
    bool Ap_is_32 = A->p_is_32 ;
    bool Aj_is_32 = A->j_is_32 ;
    bool Ai_is_32 = A->i_is_32 ;
    bool Cp_is_32, Cj_is_32, Ci_is_32 ;

    // get the pji controls of C
    int C_pji_controls [3] ;
    GB_pji_controls (C_pji_controls, C) ;
    GB_determine_pji_is_32 (&Cp_is_32, &Cj_is_32, &Ci_is_32,
        GB_sparsity (A), anz, avlen, avdim, C_pji_controls) ;

    //--------------------------------------------------------------------------
    // assmble pending tuples if integers are changing 
    //--------------------------------------------------------------------------

    if (GB_PENDING (A) && (Ci_is_32 != Ai_is_32 || Cj_is_32 != Aj_is_32))
    { 
        // A has pending tuples.  This method does not cast the integers in
        // A->Pending, so assemble them now.
        GB_MATRIX_WAIT (A) ;

        // the sparsity of A may have changed, so recompute the properties
        // of A and C
        anz = GB_nnz_held (A) ;
        Ap_is_32 = A->p_is_32 ;
        Aj_is_32 = A->j_is_32 ;
        Ai_is_32 = A->i_is_32 ;
        GB_determine_pji_is_32 (&Cp_is_32, &Cj_is_32, &Ci_is_32,
            GB_sparsity (A), anz, avlen, avdim, C_pji_controls) ;
    }

    //--------------------------------------------------------------------------
    // determine if C should be constructed as a bitmap or full matrix
    //--------------------------------------------------------------------------

    bool C_is_hyper = GB_IS_HYPERSPARSE (A) ;
    bool C_is_bitmap = GB_IS_BITMAP (A) ;
    bool C_is_full = GB_as_if_full (A) && !C_is_bitmap && !C_is_hyper ;

    //--------------------------------------------------------------------------
    // determine the number of threads to use
    //--------------------------------------------------------------------------

    int64_t anvals = A->nvals ;
    anz = GB_nnz_held (A) ;
    int64_t anvec = A->nvec ;
    int nthreads_max = GB_Context_nthreads_max ( ) ;
    double chunk = GB_Context_chunk ( ) ;
    int nthreads = GB_nthreads (anz, chunk, nthreads_max) ;

    //--------------------------------------------------------------------------
    // clear C and transplant the type, size, format, and pending tuples
    //--------------------------------------------------------------------------

    // free all content of C
    GB_phybix_free (C) ;

    ASSERT (!GB_PENDING (C)) ;
    ASSERT (!GB_ZOMBIES (C)) ;
    ASSERT (!GB_JUMBLED (C)) ;

    // It is now safe to change the type and dimension of C
    C->type = ctype ;
    C->is_csc = A->is_csc ;
    C->vlen = avlen ;
    C->vdim = avdim ;
    GB_nvec_nonempty_set (C, GB_nvec_nonempty_get (A)) ;
    C->iso = A_iso ;

    C->p_is_32 = Cp_is_32 ;
    C->j_is_32 = Cj_is_32 ;
    C->i_is_32 = Ci_is_32 ;

    // C is not shallow, and has no content yet
    ASSERT (!GB_is_shallow (C)) ;
    ASSERT (C->p == NULL) ;
    ASSERT (C->h == NULL) ;
    ASSERT (C->b == NULL) ;
    ASSERT (C->i == NULL) ;
    ASSERT (C->x == NULL) ;
    ASSERT (C->Y == NULL) ;
    ASSERT (C->Pending == NULL) ;

    //--------------------------------------------------------------------------
    // transplant A->Y into C->Y
    //--------------------------------------------------------------------------

    if (C_is_hyper && A->Y != NULL)
    {
        if (C->no_hyper_hash)
        { 
            // A has a hyper_hash matrix A->Y but C does not want it
            GB_hyper_hash_free (A) ;
        }
        else if (A->Y_shallow || GB_is_shallow (A->Y))
        { 
            // A->Y is shallow, so create a deep copy for C
            GB_OK (GB_dup (&(C->Y), A->Y, data_arena, data_arena, Werk)) ;
        }
        else
        { 
            // A->Y is not shallow, so transplant it into C
            C->Y = A->Y ;
            A->Y = NULL ;
            A->Y_shallow = false ;
        }
        C->Y_shallow = false ;
    }

    //--------------------------------------------------------------------------
    // transplant pending tuples from A to C
    //--------------------------------------------------------------------------

    C->Pending = A->Pending ;
    A->Pending = NULL ;

    //--------------------------------------------------------------------------
    // allocate new space for C->b, C->i, and C->x if A is shallow
    //--------------------------------------------------------------------------

    bool allocate_Cb = (A->b_shallow) && (C_is_bitmap) ;
    bool allocate_Ci = (A->i_shallow || Ai_is_32 != Ci_is_32)
                    && (!(C_is_full || C_is_bitmap)) ;
    bool allocate_Cx = (A->x_shallow || C->type != A->type) ;

    // allocate new components if needed
    bool ok = true ;

    if (allocate_Cb)
    { 
        // allocate new C->b component
        C->b_mem = mem ;
        C->b = GB_MALLOC_MEMORY (anz, sizeof (int8_t), &(C->b_mem)) ;
        ok = ok && (C->b != NULL) ;
    }

    if (allocate_Ci)
    { 
        // allocate new C->i component
        size_t cisize = Ci_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
        C->i_mem = mem ;
        C->i = GB_MALLOC_MEMORY (anz, cisize, &(C->i_mem)) ;
        ok = ok && (C->i != NULL) ;
    }

    if (allocate_Cx)
    { 
        // allocate new C->x component; use calloc if C is bitmap
        C->x_mem = mem ;
        C->x = GB_XALLOC_MEMORY (C_is_bitmap, A_iso, anz, C->type->size,
            &(C->x_mem)) ;
        ok = ok && (C->x != NULL) ;
    }

    if (!ok)
    { 
        // out of memory
        GB_FREE_ALL ;
        return (GrB_OUT_OF_MEMORY) ;
    }

    //--------------------------------------------------------------------------
    // transplant or copy A->x numerical values
    //--------------------------------------------------------------------------

    ASSERT_TYPE_OK (C->type, "target C->type for values", GB0) ;
    ASSERT_TYPE_OK (A->type, "source A->type for values", GB0) ;

    if (C->type == A->type)
    {
        // types match
        if (A->x_shallow)
        { 
            // A is shallow so make a deep copy; no typecast needed
            GB_OK (GB_cast_matrix (C, A)) ;
            A->x = NULL ;
        }
        else
        { 
            // OK to move pointers instead
            C->x = A->x ; C->x_mem = A->x_mem ;
            A->x = NULL ;
        }
    }
    else
    {
        // types differ, must typecast from A to C.
        GB_OK (GB_cast_matrix (C, A)) ;
        if (!A->x_shallow)
        { 
            GB_FREE_MEMORY (&(A->x), A->x_mem) ;
        }
        A->x = NULL ;
    }

    ASSERT (A->x == NULL) ;     // has been freed or removed
    A->x_shallow = false ;
    C->x_shallow = false ;

    //--------------------------------------------------------------------------
    // transplant A->p vector pointers and A->h hyperlist
    //--------------------------------------------------------------------------

    if (C_is_full || C_is_bitmap)
    { 

        //----------------------------------------------------------------------
        // C is full or bitmap: C->p and C->h do not exist
        //----------------------------------------------------------------------

        C->plen = -1 ;
        C->nvec = avdim ;

    }
    else if (A->p_shallow || A->h_shallow
          || Aj_is_32 != Cj_is_32
          || Ap_is_32 != Cp_is_32)
    {

        //----------------------------------------------------------------------
        // A->p or A->h are shallow copies or the wrong size; make a deep copy
        //----------------------------------------------------------------------

        int nth = GB_nthreads (anvec, chunk, nthreads_max) ;
        GB_Type_code Cp_code = Cp_is_32 ? GB_UINT32_code : GB_UINT64_code ;
        GB_Type_code Ap_code = Ap_is_32 ? GB_UINT32_code : GB_UINT64_code ;
        size_t cpsize = Cp_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
        size_t cjsize = Cj_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;

        if (A->h != NULL)
        {
            // A is hypersparse, create new C->p and C->h
            C->plen = GB_IMAX (1, anvec) ;
            C->nvec = anvec ;
            C->p_mem = mem ;
            C->h_mem = mem ;
            C->p = GB_MALLOC_MEMORY (C->plen+1, cpsize, &(C->p_mem)) ;
            C->h = GB_MALLOC_MEMORY (C->plen  , cjsize, &(C->h_mem)) ;
            if (C->p == NULL || C->h == NULL)
            { 
                // out of memory
                GB_FREE_ALL ;
                return (GrB_OUT_OF_MEMORY) ;
            }

            // copy A->p and A->h into the newly created C->p and C->h
            GB_Type_code Cj_code = Cj_is_32 ? GB_UINT32_code : GB_UINT64_code ;
            GB_Type_code Aj_code = Aj_is_32 ? GB_UINT32_code : GB_UINT64_code ;
            GB_cast_int (C->p, Cp_code, GB_arena (C->p_mem),
                         A->p, Ap_code, GB_arena (A->p_mem), anvec+1, nth) ;
            GB_cast_int (C->h, Cj_code, GB_arena (C->h_mem),
                         A->h, Aj_code, GB_arena (A->h_mem), anvec, nth) ;
            /*
            GB_memcpy (C->p, GB_arena (C->p_mem),
                       A->p, GB_arena (A->p_mem), (anvec+1) * psize, nth) ;
            GB_memcpy (C->h, GB_arena (C->h_mem),
                       A->h, GB_arena (A->h_mem), anvec * jsize, nth) ;
            */

        }
        else
        {
            // A is sparse, create new C->p
            C->plen = avdim ;
            C->nvec = avdim ;
            C->p_mem = mem ;
            C->p = GB_MALLOC_MEMORY (C->plen+1, cpsize, &(C->p_mem)) ;
            if (C->p == NULL)
            { 
                // out of memory
                GB_FREE_ALL ;
                return (GrB_OUT_OF_MEMORY) ;
            }

            // copy A->p into the newly created C->p
            GB_cast_int (C->p, Cp_code, GB_arena (C->p_mem),
                         A->p, Ap_code, GB_arena (A->p_mem), avdim+1, nth) ;
            /*
            GB_memcpy (C->p, GB_arena (C->p_mem),
                       A->p, GB_arena (A->p_mem), (avdim+1) * psize, nth) ;
            */
        }

    }
    else
    { 

        //----------------------------------------------------------------------
        // both A->p and A->h not shallow and right size: quick transplant
        //----------------------------------------------------------------------

        // Quick transplant of A->p and A->h into C.  This works for both
        // sparse and hypersparse cases.
        ASSERT (C->p == NULL) ;
        ASSERT (C->h == NULL) ;
        C->p = A->p ; C->p_mem = A->p_mem ;
        C->h = A->h ; C->h_mem = A->h_mem ;
        C->plen = A->plen ;
        C->nvec = anvec ;

        A->p = NULL ;
        A->h = NULL ;
        A->p_shallow = false ;
        A->h_shallow = false ;
        C->p_shallow = false ;
        C->h_shallow = false ;
    }

    // free any remaining non-shallow A->p and A->h content of A
    GB_phy_free (A) ;

    C->nvals = anvals ;
    C->magic = GB_MAGIC ;           // C is now initialized
    A->magic = GB_MAGIC2 ;          // A is now invalid

    //--------------------------------------------------------------------------
    // transplant or copy A->i row indices
    //--------------------------------------------------------------------------

    if (C_is_full || C_is_bitmap)
    { 

        //----------------------------------------------------------------------
        // C is full or bitmap
        //----------------------------------------------------------------------

        // C is full or bitmap; C->i stays NULL
        C->i = NULL ;

    }
    else if (A->i_shallow || Ai_is_32 != Ci_is_32)
    { 

        //----------------------------------------------------------------------
        // A->i is a shallow copy or wrong size: make a deep copy
        //----------------------------------------------------------------------

        // copy A->i into C->i
        GB_Type_code Ci_code = Ci_is_32 ? GB_INT32_code : GB_INT64_code ;
        GB_Type_code Ai_code = Ai_is_32 ? GB_INT32_code : GB_INT64_code ;
        GB_cast_int (C->i, Ci_code, GB_arena (C->i_mem),
                     A->i, Ai_code, GB_arena (A->i_mem), anz, nthreads) ;
        /*
        GB_memcpy (C->i, GB_arena (C->i_mem),
                   A->i, GB_arena (A->i_mem), anz * isize, nthreads) ;
        */
        // A->i = NULL ;
        // A->i_shallow = false ;

    }
    else
    { 

        //----------------------------------------------------------------------
        // A->i is not shallow, so just transplant the pointer from A to C
        //----------------------------------------------------------------------

        C->i = A->i ; C->i_mem = A->i_mem ;
        A->i = NULL ;
        A->i_shallow = false ;
    }

    C->i_shallow = false ;
    C->nzombies = A->nzombies ;     // zombies may have been transplanted into C
    C->jumbled = A->jumbled ;       // C is jumbled if A is jumbled

    //--------------------------------------------------------------------------
    // transplant or copy A->b bitmap
    //--------------------------------------------------------------------------

    if (!C_is_bitmap)
    { 

        //----------------------------------------------------------------------
        // A is not bitmap; A->b does not exist
        //----------------------------------------------------------------------

        // C is not bitmap; C->b stays NULL
        C->b = NULL ;

    }
    else if (A->b_shallow)
    { 

        //----------------------------------------------------------------------
        // A->b is a shallow copy of another matrix, so we need a deep copy
        //----------------------------------------------------------------------

        // copy A->b into C->b
        GB_memcpy (C->b, GB_arena (C->b_mem),
                   A->b, GB_arena (A->b_mem), anz * sizeof (int8_t), nthreads) ;
        A->b = NULL ;
        A->b_shallow = false ;

    }
    else
    { 

        //----------------------------------------------------------------------
        // A->b is not shallow, so just transplant the pointer from A to C
        //----------------------------------------------------------------------

        C->b = A->b ; C->b_mem = A->b_mem ;
        A->b = NULL ;
        A->b_shallow = false ;
    }

    C->b_shallow = false ;

    //--------------------------------------------------------------------------
    // free A; all content is now in C, and return result
    //--------------------------------------------------------------------------

    GB_Matrix_free (Ahandle) ;
    ASSERT_MATRIX_OK (C, "C after transplant", GB0) ;
    return (GrB_SUCCESS) ;
}

