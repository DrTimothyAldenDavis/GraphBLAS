//------------------------------------------------------------------------------
// GB_mex_test70: ensure build does not drop matrix settings
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// When GraphBLAS v10.5.3 and earlier rebuilds an output in place from another
// matrix, the output loses its settings: its name (GrB_NAME), which also
// leaks, its integer hints, and (except in Method 24) its sparsity control.
//
// Methods 05e (C<M,struct> = scalar, C empty) and 25 (C<M,struct> = A, C
// empty, A full) rebuild C from the pattern of M, Method 24 (C = A, unless C
// and A are both dense) and GxB_*_sort (C not A) from A.  All four call
// GB_dup_worker with C's own header.  GB_new, called by GB_dup_worker, resets
// that header's settings: it sets C->user_name to NULL without freeing it, the
// integer hints to 0 (the global default), and the sparsity control and
// switches to their defaults.  GB_dup_worker then gives C a copy of the
// source's name and sparsity control.  So C ends with the name of M or A (or
// "" if that has none), the old string is never freed, its
// GxB_ROWINDEX_INTEGER_HINT and GxB_OFFSET_INTEGER_HINT are back to 0, and its
// sparsity control is the source's.  Method 24 saves and restores the sparsity
// control and switches, but not the name or hints.  The switches are not
// checked here; ../assign_empty_sparsity_control shows them for 05e and 25.
//
// GraphBLAS is started with GxB_init and counting malloc/calloc/realloc/free.
// Each case runs twice; the first run warms up anything GraphBLAS keeps
// between calls, and the second counts the blocks still live after C, M and A
// are freed.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#define N 1000

typedef enum
{
    SCALAR_05E,     // C<M,struct> = scalar, C empty: Method 05e
    FULL_A_25,      // C<M,struct> = A, C empty, A full: Method 25
    SPARSE_A_24,    // C = A, A sparse, C has an entry: Method 24
    SORT,           // C = sort (A), A sparse: GxB_*_sort
    SCALAR_ENTRY,   // C<M,struct> = scalar, C has an entry (control)
    NCASES
}
kind_t ;

static const char *case_name [ ] =
{
    "C empty, C<M,struct> = 1 (05e)",
    "C empty, C<M,struct> = A full (25)",
    "C with an entry, C = A sparse (24)",
    "C = sort (A sparse)",
    "C with an entry, C<M,struct> = 1",
} ;

//------------------------------------------------------------------------------
// run: run a test case
//------------------------------------------------------------------------------

// run one case: return C's name, hints and sparsity control afterward

#undef  FREE_ALL
#define FREE_ALL            \
{                           \
    GrB_Matrix_free (&C) ;  \
    GrB_Matrix_free (&A) ;  \
    GrB_Matrix_free (&M) ;  \
}

static void run (kind_t kind, bool matrix, const char *other_name,
    char *name, int32_t *hints, int32_t *control)
{
    GrB_Info info ;
    GrB_Matrix C = NULL, M = NULL, A = NULL ;

    uint64_t ncols = matrix ? 2 : 1 ;

    // M: structural mask with 2 entries
    OK (GrB_Matrix_new (&M, GrB_BOOL, N, ncols)) ;
    OK (GrB_Matrix_setElement_BOOL (M, true, 1, 0)) ;
    OK (GrB_Matrix_setElement_BOOL (M, true, 3, 0)) ;
    OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;

    // A: full for Method 25, sparse (2 entries) otherwise
    OK (GrB_Matrix_new (&A, GrB_INT64, N, ncols)) ;
    if (kind == FULL_A_25)
    {
        OK (GrB_Matrix_assign_INT64 (A, NULL, NULL, 7, GrB_ALL, N, GrB_ALL,
            ncols, NULL)) ;
    }
    else
    {
        OK (GrB_Matrix_setElement_INT64 (A, 7, 2, 0)) ;
        OK (GrB_Matrix_setElement_INT64 (A, 5, 5, 0)) ;
    }
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;

    if (other_name != NULL)
    {
        OK (GrB_Matrix_set_String (M, (char *) other_name, GrB_NAME)) ;
        OK (GrB_Matrix_set_String (A, (char *) other_name, GrB_NAME)) ;
    }

    // C: named "levels", with 64-bit integer hints, held as sparse.  (Bitmap
    // would be easier to see, but C = A into a bitmap C does not use Method
    // 24.)
    OK (GrB_Matrix_new (&C, GrB_INT64, N, ncols)) ;
    if (kind == SPARSE_A_24 || kind == SCALAR_ENTRY)
    {
        OK (GrB_Matrix_setElement_INT64 (C, 0, 0, 0)) ;
        OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    }
    OK (GrB_Matrix_set_String (C, "levels", GrB_NAME)) ;
    OK (GrB_Matrix_set_INT32 (C, 64, GxB_ROWINDEX_INTEGER_HINT)) ;
    OK (GrB_Matrix_set_INT32 (C, 64, GxB_OFFSET_INTEGER_HINT)) ;
    OK (GrB_Matrix_set_INT32 (C, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;

    // a Vector case uses the GrB_Vector methods on N-by-1 objects
    GrB_Vector c = (GrB_Vector) C ;
    GrB_Vector m = (GrB_Vector) M ;
    GrB_Vector a = (GrB_Vector) A ;
    switch (kind)
    {
        case SCALAR_05E :
        case SCALAR_ENTRY :
            if (matrix)
            {
                OK (GrB_Matrix_assign_INT64 (C, M, NULL, 1, GrB_ALL, N,
                    GrB_ALL, ncols, GrB_DESC_S)) ;
            }
            else
            {
                OK (GrB_Vector_assign_INT64 (c, m, NULL, 1, GrB_ALL, N,
                    GrB_DESC_S)) ;
            }
            break ;

        case FULL_A_25 :
            if (matrix)
            {
                OK (GrB_Matrix_assign (C, M, NULL, A, GrB_ALL, N,
                    GrB_ALL, ncols, GrB_DESC_S)) ;
            }
            else
            {
                OK (GrB_Vector_assign (c, m, NULL, a, GrB_ALL, N,
                    GrB_DESC_S)) ;
            }
            break ;

        case SPARSE_A_24 :
            if (matrix)
            {
                OK (GrB_Matrix_assign (C, NULL, NULL, A, GrB_ALL, N,
                    GrB_ALL, ncols, NULL)) ;
            }
            else
            {
                OK (GrB_Vector_assign (c, NULL, NULL, a, GrB_ALL, N, NULL)) ;
            }
            break ;

        default :   // SORT
            if (matrix)
            {
                OK (GxB_Matrix_sort (C, NULL, GrB_LT_INT64, A, NULL)) ;
            }
            else
            {
                OK (GxB_Vector_sort (c, NULL, GrB_LT_INT64, a, NULL)) ;
            }
            break ;
    }

    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_get_String (C, name, GrB_NAME)) ;
    OK (GrB_Matrix_get_INT32 (C, &hints [0], GxB_ROWINDEX_INTEGER_HINT)) ;
    OK (GrB_Matrix_get_INT32 (C, &hints [1], GxB_OFFSET_INTEGER_HINT)) ;
    OK (GrB_Matrix_get_INT32 (C, control, GxB_SPARSITY_CONTROL)) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test70 mexFunction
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

    bool burble = false ;

    int burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burble, GxB_BURBLE)) ;

    int ver [3] ;
    OK (GxB_get (GxB_LIBRARY_VERSION, ver)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;
    printf ("C is named \"levels\", with row index and offset hints 64 and "
        "sparsity control %d (sparse);\nM and A are unnamed or named "
        "\"frontier\" (control %d, auto)\n", GxB_SPARSE,
        GxB_AUTO_SPARSITY) ;

    //--------------------------------------------------------------------------
    // run the tests
    //--------------------------------------------------------------------------

    int bugs = 0 ;
    for (int k = 0 ; k < NCASES ; k++)
    {
        for (int matrix = 0 ; matrix <= 1 ; matrix++)
        {
            for (int named = 0 ; named <= 1 ; named++)
            {
                const char *other = named ? "frontier" : NULL ;
                char name [GxB_MAX_NAME_LEN] ;
                int32_t hints [2], control ;
                run ((kind_t) k, matrix, other, name, hints, &control) ;
                run ((kind_t) k, matrix, other, name, hints, &control) ;
                bool bad = (strcmp (name, "levels") != 0 ||
                    hints [0] != 64 || hints [1] != 64 ||
                    control != GxB_SPARSE) ;
                bugs += bad ;
                char what [128], quoted [GxB_MAX_NAME_LEN + 2] ;
                snprintf (what, sizeof (what), "%s %s, %s:",
                    matrix ? "Matrix" : "Vector", case_name [k],
                    named ? "named" : "unnamed") ;
                snprintf (quoted, sizeof (quoted), "\"%s\"", name) ;
                printf ("%s %-54s name %-11s hints %2d,%2d control %2d\n",
                    bad ? "BUG:" : "ok: ", what, quoted,
                    hints [0], hints [1], control) ;
            }
        }
    }

    printf ("bugs: %d\n", bugs) ;
    CHECK (bugs == 0) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

