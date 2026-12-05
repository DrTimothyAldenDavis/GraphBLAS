//------------------------------------------------------------------------------
// GB_mex_test64: GxB_import with NULL Ax array
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier: GxB_import mishandles a NULL values array.
// A NULL Ax handle crashes, and no values are accepted for a matrix whose
// pattern has entries.
//
// GB_import says "Ax and (*Ax) are ignored if Ax_memsize is zero", but its
// size checks read *Ax, so a NULL Ax handle crashes inside the import.  And a
// non-iso import is let through with (Ax_memsize == 0 && *Ax == NULL) whatever
// the pattern says.  GraphBLAS treats A->x == NULL as "no entries" (GB_nnz
// returns 0), but A->p and A->i (or A->b, or the full shape) still describe
// entries, and methods that follow them read A->x.  A secure import rejects
// the sparse, hypersparse and bitmap ones (GrB_INVALID_OBJECT), but it accepts
// the full one, and a NULL handle crashes it too.
//
// status: 0 no case crashed, and every import with entries but no values
// was rejected; 1 a case crashed or was accepted; 2 a GraphBLAS call failed
// unexpectedly.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

typedef enum
{
    NULL_HANDLE,        // CSC with no entries, Ax handle NULL, non-iso
    NULL_HANDLE_ISO,    // CSC with no entries, Ax handle NULL, iso
    SPARSE,             // CSC with 1 entry, *Ax NULL
    HYPER,              // HyperCSC with 1 entry, *Ax NULL
    BITMAP,             // BitmapC with 1 entry, *Ax NULL
    FULL,               // FullC 2x2, *Ax NULL
    EMPTY,              // CSC with no entries, *Ax NULL (control)
    SECURE,             // CSC with 1 entry, *Ax NULL, secure (control)
    NCASES
}
kind_t ;

static const struct { const char *what ; bool has_entries ; } cases [ ] =
{
    { "CSC, no entries, Ax handle NULL",              false },
    { "CSC, no entries, Ax handle NULL, iso",         false },
    { "CSC, 1 entry, *Ax NULL",                       true  },
    { "HyperCSC, 1 entry, *Ax NULL",                  true  },
    { "BitmapC, 1 entry, *Ax NULL",                   true  },
    { "FullC 2x2, *Ax NULL",                          true  },
    { "CSC, no entries, *Ax NULL (control)",          false },
    { "CSC, 1 entry, *Ax NULL, secure (control)",     true  },
} ;

//------------------------------------------------------------------------------
// new_array: allocate and fill a new array
//------------------------------------------------------------------------------

static uint64_t *new_array (int n, const uint64_t *x)
{
    uint64_t *p = malloc (n * sizeof (uint64_t)) ;
    memcpy (p, x, n * sizeof (uint64_t)) ;
    return (p) ;
}

//------------------------------------------------------------------------------
// child: run a single test
//------------------------------------------------------------------------------

// child: import a 2x2 FP64 matrix with Ax_size 0 and no values, then use it.
// It exits 0 if the import was rejected, 3 if it was accepted and every call
// returned, and 2 on an unexpected error.

#undef  FREE_ALL
#define FREE_ALL                                        \
{                                                       \
    GrB_Descriptor_free (&desc) ;                       \
    GrB_Matrix_free (&A) ;                              \
    if (Ap != NULL) { free (Ap) ; } Ap = NULL ;         \
    if (Ah != NULL) { free (Ah) ; } Ah = NULL ;         \
    if (Ai != NULL) { free (Ai) ; } Ai = NULL ;         \
    if (Ab != NULL) { free (Ab) ; } Ab = NULL ;         \
}

static int child (kind_t kind)
{
    GrB_Info info ;
    GrB_Descriptor desc = NULL ;
    GrB_Matrix A = NULL ;
    uint64_t *Ap = NULL, *Ah = NULL, *Ai = NULL ;
    int8_t *Ab = NULL ;

    if (kind == SECURE)
    {
        OK (GrB_Descriptor_new (&desc)) ;
        OK (GrB_set (desc, GxB_SECURE_IMPORT, GxB_IMPORT)) ;
    }

    void *Ax = NULL ;
    void **Ax_handle = (kind == NULL_HANDLE || kind == NULL_HANDLE_ISO) ?
        NULL : &Ax ;
    bool iso = (kind == NULL_HANDLE_ISO) ;
    const uint64_t P1 [3] = {0, 1, 1}, P0 [3] = {0, 0, 0}, I0 [1] = {0},
        PH [2] = {0, 1}, H [1] = {0} ;

    switch (kind)
    {
        case SPARSE :
        case SECURE :
        {
            Ap = new_array (3, P1) ;
            Ai = new_array (1, I0) ;
            info = GxB_Matrix_import_CSC (&A, GrB_FP64, 2, 2, &Ap, &Ai,
                Ax_handle, 3 * sizeof (uint64_t), sizeof (uint64_t), 0, iso,
                false, desc) ;
            break ;
        }

        case HYPER :
        {
            Ap = new_array (2, PH) ;
            Ah = new_array (1,  H) ;
            Ai = new_array (1, I0) ;
            info = GxB_Matrix_import_HyperCSC (&A, GrB_FP64, 2, 2, &Ap, &Ah,
                &Ai, Ax_handle, 2 * sizeof (uint64_t), sizeof (uint64_t),
                sizeof (uint64_t), 0, iso, 1, false, desc) ;
            break ;
        }

        case BITMAP :
        {
            Ab = calloc (4, 1) ;
            Ab [0] = 1 ;
            info = GxB_Matrix_import_BitmapC (&A, GrB_FP64, 2, 2, &Ab,
                Ax_handle, 4, 0, iso, 1, desc) ;
            break ;
        }

        case FULL :
        {
            info = GxB_Matrix_import_FullC (&A, GrB_FP64, 2, 2, Ax_handle, 0,
                iso, desc) ;
            break ;
        }

        default :   // NULL_HANDLE, NULL_HANDLE_ISO, EMPTY
        {
            Ap = new_array (3, P0) ;
            Ai = NULL ;
            info = GxB_Matrix_import_CSC (&A, GrB_FP64, 2, 2, &Ap, &Ai,
                Ax_handle, 3 * sizeof (uint64_t), 0, 0, iso, false, desc) ;
            break ;
        }
    }

    if (info != GrB_SUCCESS)
    {
        FREE_ALL ;
        printf ("  import returned %d\n", (int) info) ;
        fflush (stdout) ;
        return (info == GrB_INVALID_VALUE || info == GrB_INVALID_OBJECT ?
            0 : 2) ;
    }

    uint64_t nvals = 0 ;
    OK (GrB_Matrix_nvals (&nvals, A)) ;
    printf ("  import accepted, nvals %d\n", (int) nvals) ;
    fflush (stdout) ;
    OK (info) ;

    double x = -1 ;
    info = GrB_Matrix_extractElement_FP64 (&x, A, 0, 0) ;
    printf ("  extractElement (0,0): info %d\n", (int) info) ;
    fflush (stdout) ;
    OK (info) ;

    info = GrB_Matrix_reduce_FP64 (&x, NULL, GrB_PLUS_MONOID_FP64, A, NULL) ;
    printf ("  reduce: info %d, sum %g\n", (int) info, x) ;
    fflush (stdout) ;
    OK (info) ;

    FREE_ALL ;
    return (3) ;
}

//------------------------------------------------------------------------------
// GB_mex_test64 mexFunction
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

    // use malloc/free throughout, because GxB_import assumes arena 0.
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 0, GxB_ARENA_DATA)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 0, GxB_ARENA_HEADER)) ;

    int ver [3] ;
    GxB_get (GxB_LIBRARY_VERSION, ver) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d (2x2 FP64, Ax_size 0)\n",
        ver [0], ver [1], ver [2]) ;

    //--------------------------------------------------------------------------
    // test each case
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < NCASES ; k++)
    {
        printf ("%s:\n", cases [k].what) ;
        int status = child ((kind_t) k) ;
        if (status == 2)
        {
            printf ("FAIL: unexpected error\n") ;
            CHECK (0) ;
        }
        else if (status == 3 && cases [k].has_entries)
        {
            printf ("BUG: accepted a matrix with entries and no values\n") ;
            CHECK (0) ;
        }
        else
        {
            printf ("ok\n") ;
        }
    }
    printf ("OK: nothing crashed, and every import with entries but no "
        "values was rejected\n") ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

