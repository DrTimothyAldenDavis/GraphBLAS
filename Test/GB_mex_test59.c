//------------------------------------------------------------------------------
// GB_mex_test59: C<M>+=A with a full mask M and sparse C
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier: C<M> += A, by GrB_Matrix_assign or
// GrB_Vector_assign with a full mask M and sparse C and A, segfaults (method
// 08n) once a vector of M has more than 32 times the entries of A's.
//
// GB_subassign_08n_template.c handles that case ("M(:,j) is much denser than
// A(:,j)") by looking up M(i,j) for each entry of A(:,j) with
// GB_MIJ_BINARY_SEARCH_OR_DENSE_LOOKUP, but it sets `mjdense = false`
// ("FUTURE::: exploit dense mask"). So for a full M, which has no Mi array,
// the macro binary-searches Mi, a NULL pointer. Methods 08s and 06s set
// `mjdense = (pM_end - pM_start) == Mvlen` instead.
//
// Replace is no protection: GB_assign_prep clears C_replace when C is empty,
// so C<M,replace> += A into an empty C is method 08n too.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

static bool burble = false ;

typedef struct
{
    const char *what ;
    GrB_Index n ;       // columns of C, A and M (or size of the vectors)
    int ajnz ;          // entries in A's one row
    bool accum ;        // C += A (accum = PLUS) or C = A
    bool structural ;   // GrB_DESC_S or a valued mask
    bool vector ;       // GrB_Vector_assign instead of GrB_Matrix_assign
    bool m_bitmap ;     // M held as bitmap instead of full
    bool replace ;      // GrB_REPLACE (with empty C: GB_assign_prep clears it)
    bool c_empty ;      // C starts with no entries
    bool crashes ;      // what 10.5.3 does
} mre_case ;

//------------------------------------------------------------------------------
// new_C: construct the test matrix C
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Matrix_free (&C) ;                          \
}

// C and A are 1-by-n (or size n): C has entries at 0 and n-1, A has ajnz
// entries at the end, so C(n-1) is in both and the accumulator is used. M is
// full, every entry true.

static GrB_Matrix new_C (GrB_Index n, bool empty)
{
    GrB_Info info ;
    GrB_Matrix C = NULL ;

    OK (GrB_Matrix_new (&C, GrB_INT64, 1, n)) ;
    if (!empty) OK (GrB_Matrix_setElement_INT64 (C, 1, 0, 0)) ;
    if (!empty) OK (GrB_Matrix_setElement_INT64 (C, 1, 0, n-1)) ;
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_set_INT32 (C, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    return (C) ;
}

//------------------------------------------------------------------------------
// new_w: construct the test vector w
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&w) ;                          \
}

static GrB_Vector new_w (GrB_Index n, bool empty)
{
    GrB_Info info ;
    GrB_Vector w = NULL ;

    OK (GrB_Vector_new (&w, GrB_INT64, n)) ;
    if (!empty) OK (GrB_Vector_setElement_INT64 (w, 1, 0)) ;
    if (!empty) OK (GrB_Vector_setElement_INT64 (w, 1, n-1)) ;
    OK (GrB_Vector_wait (w, GrB_MATERIALIZE)) ;
    OK (GrB_Vector_set_INT32 (w, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    return (w) ;
}

//------------------------------------------------------------------------------
// same: true if X and Y have the same entries (or vectors x and y)
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

static bool same
(
    GrB_Index n,
    GrB_Matrix X,
    GrB_Matrix Y,
    GrB_Vector x,
    GrB_Vector y)
{

    GrB_Info info ;
    GrB_Index nx, ny ;
    if (x != NULL)
    {
        OK (GrB_Vector_nvals (&nx, x)) ;
        OK (GrB_Vector_nvals (&ny, y)) ;
    }
    else
    {
        OK (GrB_Matrix_nvals (&nx, X)) ;
        OK (GrB_Matrix_nvals (&ny, Y)) ;
    }
    if (nx != ny) return (false) ;
    for (GrB_Index j = 0 ; j < n ; j++)
    {
        int64_t a = 0, b = 0 ;
        GrB_Info ia, ib ;
        if (x != NULL)
        {
            ia = GrB_Vector_extractElement_INT64 (&a, x, j) ;
            ib = GrB_Vector_extractElement_INT64 (&b, y, j) ;
        }
        else
        {
            ia = GrB_Matrix_extractElement_INT64 (&a, X, 0, j) ;
            ib = GrB_Matrix_extractElement_INT64 (&b, Y, 0, j) ;
        }
        if (ia != ib || (ia == GrB_SUCCESS && a != b)) return (false) ;
    }
    return (true) ;
}

//------------------------------------------------------------------------------
// run: C<M> += A for one case, then the same without M on a copy of C
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&w) ;                          \
    GrB_Vector_free (&w2) ;                         \
    GrB_Vector_free (&u) ;                          \
    GrB_Vector_free (&m) ;                          \
    GrB_Matrix_free (&C) ;                          \
    GrB_Matrix_free (&C2) ;                         \
    GrB_Matrix_free (&A) ;                          \
    GrB_Matrix_free (&M) ;                          \
}

static void run (const mre_case *c)
{
    GrB_Info info ;
    GrB_Vector w = NULL, w2 = NULL, u = NULL, m = NULL ;
    GrB_Matrix C = NULL, C2 = NULL, A = NULL, M = NULL  ;

    printf ("test: [%-40s]:\n", c->what) ;

    GrB_Index n = c->n ;

    GrB_Descriptor desc =
        c->structural ? (c->replace ? GrB_DESC_RS : GrB_DESC_S)
                      : (c->replace ? GrB_DESC_R : NULL) ;
    GrB_BinaryOp accum = c->accum ? GrB_PLUS_INT64 : NULL ;
    bool ok ;

    if (c->vector)
    {
        w = new_w (n, c->c_empty) ;
        w2 = new_w (n, c->c_empty) ;
        OK (GrB_Vector_new (&u, GrB_INT64, n)) ;
        OK (GrB_Vector_new (&m, GrB_BOOL, n)) ;
        for (int k = 0 ; k < c->ajnz ; k++)
        {
            OK (GrB_Vector_setElement_INT64 (u, 2, n-1-k)) ;
        }
        // m full:
        OK (GrB_Vector_assign_BOOL (m, NULL, NULL, true, GrB_ALL, n, NULL)) ;
        OK (GrB_Vector_wait (u, GrB_MATERIALIZE)) ;
        OK (GrB_Vector_wait (m, GrB_MATERIALIZE)) ;
        OK (GrB_Vector_set_INT32 (u, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
        if (c->m_bitmap)
        {
            OK (GrB_Vector_set_INT32 (m, GxB_BITMAP, GxB_SPARSITY_CONTROL)) ;
        }
        if (burble)
        {
            OK (GrB_set (GrB_GLOBAL, (int32_t) true, GxB_BURBLE)) ;
        }
        OK (GrB_Vector_assign (w, m, accum, u, GrB_ALL, n, desc)) ;
        if (burble)
        {
            OK (GrB_set (GrB_GLOBAL, (int32_t) false, GxB_BURBLE)) ;
            printf ("\n") ;
        }
        OK (GrB_Vector_assign (w2, NULL, accum, u, GrB_ALL, n, NULL)) ;
        ok = same (n, NULL, NULL, w, w2) ;
    }
    else
    {
        C = new_C (n, c->c_empty) ;
        C2 = new_C (n, c->c_empty), A, M ;
        OK (GrB_Matrix_new (&A, GrB_INT64, 1, n)) ;
        OK (GrB_Matrix_new (&M, GrB_BOOL, 1, n)) ;
        for (int k = 0 ; k < c->ajnz ; k++)
        {
            OK (GrB_Matrix_setElement_INT64 (A, 2, 0, n-1-k)) ;
        }
        // make M full
        OK (GrB_Matrix_assign_BOOL (M, NULL, NULL, true, GrB_ALL, 1,
            GrB_ALL, n, NULL)) ;
        OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
        OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;
        OK (GrB_Matrix_set_INT32 (A, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
        if (c->m_bitmap)
        {
            OK (GrB_Matrix_set_INT32 (M, GxB_BITMAP, GxB_SPARSITY_CONTROL)) ;
        }
        if (burble)
        {
            OK (GrB_set (GrB_GLOBAL, (int32_t) true, GxB_BURBLE)) ;
        }
        OK (GrB_Matrix_assign (C, M, accum, A, GrB_ALL, 1, GrB_ALL, n, desc)) ;
        if (burble)
        {
            OK (GrB_set (GrB_GLOBAL, (int32_t) false, GxB_BURBLE)) ;
            printf ("\n") ;
        }
        OK (GrB_Matrix_assign (C2, NULL, accum, A, GrB_ALL, 1,
            GrB_ALL, n, NULL)) ;
        ok = same (n, C, C2, NULL, NULL) ;
    }
    CHECK (ok) ;
    printf ("test OK\n") ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test59 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    //--------------------------------------------------------------------------
    // startup GraphBLAS
    //--------------------------------------------------------------------------

    GrB_Info info ;
    bool malloc_debug = GB_mx_get_global (true) ;

    int ctrl, burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &ctrl, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_OFF, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;

    //--------------------------------------------------------------------------
    // define the test cases
    //--------------------------------------------------------------------------

    // what                                      n  ajnz accum struct vector Mbitmap replace Cempty crashes
    const mre_case cases [ ] = {
        { "C<M,struct> += A, 1x33, 1 entry in A",  33, 1, true,  true,  false, false, false, false, true  },
        { "C<M,struct> += A, 1x65, 2 entries in A",65, 2, true,  true,  false, false, false, false, true  },
        { "C<M> += A, 1x33, valued mask",          33, 1, true,  false, false, false, false, false, true  },
        { "w<m,struct> += u, size 33 (vector)",    33, 1, true,  true,  true,  false, false, false, true  },
        { "C<M,struct,replace> += A, C empty",     33, 1, true,  true,  false, false, true,  true,  true  },
        { "control: 1x32 (32 = 32 x 1, not more)", 32, 1, true,  true,  false, false, false, false, false },
        { "control: 1x64, 2 entries in A",         64, 2, true,  true,  false, false, false, false, false },
        { "control: no accum, C<M,struct> = A",    33, 1, false, true,  false, false, false, false, false },
        { "control: M bitmap (method 08s)",        33, 1, true,  true,  false, true,  false, false, false },
        { "control: replace, C not empty (12)",    33, 1, true,  true,  false, false, true,  false, false },
    } ;

    int ncases = sizeof (cases) / sizeof (cases [0]) ;

    int32_t v [3] ;
    OK (GrB_get (GrB_GLOBAL, v, GrB_LIBRARY_VER_MAJOR)) ;
    OK (GrB_get (GrB_GLOBAL, v + 1, GrB_LIBRARY_VER_MINOR)) ;
    OK (GrB_get (GrB_GLOBAL, v + 2, GrB_LIBRARY_VER_PATCH)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d, JIT off\n", v [0], v [1], v [2]) ;

    //--------------------------------------------------------------------------
    // run the test cases
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < ncases ; k++)
    {
        const mre_case *c = &cases [k] ;
        run (c) ;
    }

    //--------------------------------------------------------------------------
    // free workspace and finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, ctrl, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

