//------------------------------------------------------------------------------
// GB_mex_test78: test C=A'*B when a hyperlist includes empty vectors
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// A hypersparse matrix can have empty vectors in its hyperlist.  This occurs
// for X=E'*B if E has no entries and B is hypersparse, since the dot product
// method gives X the hyperlist of B.  A matrix created by
// GxB_Matrix_pack_HyperCSC can also have empty vectors in its hyperlist.  With
// the dot product method, C(i,j) is not present if A(:,i) or B(:,j) is one of
// these vectors.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&H) ;              \
    GrB_Matrix_free (&G) ;              \
    GrB_Matrix_free (&F) ;              \
    GrB_Matrix_free (&M) ;              \
    GrB_Matrix_free (&E) ;              \
    GrB_Matrix_free (&X) ;              \
    GrB_Matrix_free (&C1) ;             \
    GrB_Matrix_free (&C2) ;             \
    GrB_Descriptor_free (&desc) ;       \
}

#define NROWS 4
#define NCOLS 8
#define NF 5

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
    GrB_Matrix H = NULL, G = NULL, F = NULL, M = NULL, C1 = NULL, C2 = NULL ;
    GrB_Matrix E = NULL, X = NULL ;
    GrB_Descriptor desc = NULL ;

    //--------------------------------------------------------------------------
    // create H, with vectors 1, 3, 5, and 7 in its hyperlist; 1 and 5 are empty
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&H, GrB_FP64, NROWS, NCOLS)) ;
    OK (GrB_set (H, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (H, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_setElement_FP64 (H, 1, 0, 1)) ;
    OK (GrB_Matrix_setElement_FP64 (H, 2, 0, 3)) ;
    OK (GrB_Matrix_setElement_FP64 (H, 3, 2, 3)) ;
    OK (GrB_Matrix_setElement_FP64 (H, 4, 1, 5)) ;
    OK (GrB_Matrix_setElement_FP64 (H, 5, 1, 7)) ;
    OK (GrB_wait (H, GrB_MATERIALIZE)) ;

    uint64_t *Hp = NULL, *Hh = NULL, *Hi = NULL ;
    uint64_t Hp_size = 0, Hh_size = 0, Hi_size = 0, Hx_size = 0, nvec = 0 ;
    double *Hx = NULL ;
    bool iso = false ;
    OK (GxB_Matrix_unpack_HyperCSC (H, &Hp, &Hh, &Hi, (void **) &Hx,
        &Hp_size, &Hh_size, &Hi_size, &Hx_size, &iso, &nvec, NULL, NULL)) ;
    CHECK (nvec == 4 && !iso) ;

    // remove H(0,1) and H(1,5) but keep their vectors in the hyperlist
    Hi [0] = 0 ; Hx [0] = 2 ;       // H(0,3) = 2
    Hi [1] = 2 ; Hx [1] = 3 ;       // H(2,3) = 3
    Hi [2] = 1 ; Hx [2] = 5 ;       // H(1,7) = 5
    Hp [0] = 0 ; Hp [1] = 0 ; Hp [2] = 2 ; Hp [3] = 2 ; Hp [4] = 3 ;
    OK (GxB_Matrix_pack_HyperCSC (H, &Hp, &Hh, &Hi, (void **) &Hx,
        Hp_size, Hh_size, Hi_size, Hx_size, false, nvec, false, NULL)) ;
    OK (GxB_Matrix_fprint (H, "H", GxB_SILENT, NULL)) ;

    // G is the same matrix as H, with no empty vectors in its hyperlist
    OK (GrB_Matrix_new (&G, GrB_FP64, NROWS, NCOLS)) ;
    OK (GrB_set (G, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (G, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_setElement_FP64 (G, 2, 0, 3)) ;
    OK (GrB_Matrix_setElement_FP64 (G, 3, 2, 3)) ;
    OK (GrB_Matrix_setElement_FP64 (G, 5, 1, 7)) ;
    OK (GrB_wait (G, GrB_MATERIALIZE)) ;

    //--------------------------------------------------------------------------
    // C<M> = F'*H and C<M> = H'*F, with the dot product method
    //--------------------------------------------------------------------------

    OK (GrB_Descriptor_new (&desc)) ;
    OK (GrB_set (desc, GrB_TRAN, GrB_INP0)) ;
    OK (GrB_set (desc, GxB_AxB_DOT, GxB_AxB_METHOD)) ;

    GrB_Semiring semirings [4] = { GrB_PLUS_TIMES_SEMIRING_FP64,
        GxB_PLUS_PAIR_FP64, GxB_ANY_PAIR_FP64, GxB_PLUS_SECONDJ_INT64 } ;
    int sparsity [4] = { GxB_FULL, GxB_BITMAP, GxB_SPARSE, GxB_HYPERSPARSE } ;

    for (int f = 0 ; f < 4 ; f++)
    {
        // F is dense but held in any sparsity format
        GrB_Matrix_free (&F) ;
        OK (GrB_Matrix_new (&F, GrB_FP64, NROWS, NF)) ;
        OK (GrB_set (F, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
        OK (GrB_set (F, sparsity [f], GxB_SPARSITY_CONTROL)) ;
        OK (GrB_Matrix_assign_FP64 (F, NULL, NULL, 1, GrB_ALL, NROWS,
            GrB_ALL, NF, NULL)) ;
        OK (GrB_Matrix_apply_IndexOp_INT64 (F, NULL, GrB_PLUS_FP64,
            GrB_DIAGINDEX_INT64, F, 7, NULL)) ;
        OK (GrB_wait (F, GrB_MATERIALIZE)) ;

        for (int h_first = 0 ; h_first <= 1 ; h_first++)
        {
            GrB_Index nrows = h_first ? NCOLS : NF ;
            GrB_Index ncols = h_first ? NF : NCOLS ;

            for (int m = 0 ; m <= 2 ; m++)
            {
                // m = 0: no mask, 1: C<M>, 2: C<!M>, where M is diagonal
                GrB_Matrix_free (&M) ;
                if (m > 0)
                {
                    OK (GrB_Matrix_new (&M, GrB_BOOL, nrows, ncols)) ;
                    for (int k = 0 ; k < NF ; k++)
                    {
                        OK (GrB_Matrix_setElement_BOOL (M, true,
                            h_first ? (k+3) : k, h_first ? k : (k+3))) ;
                    }
                    OK (GrB_wait (M, GrB_MATERIALIZE)) ;
                }
                // GrB_DEFAULT clears the GrB_COMP setting from a prior pass
                OK (GrB_set (desc, GrB_DEFAULT, GrB_MASK)) ;
                if (m > 0)
                {
                    OK (GrB_set (desc, (m == 2) ? GrB_COMP_STRUCTURE :
                        GrB_STRUCTURE, GrB_MASK)) ;
                }

                for (int s = 0 ; s < 4 ; s++)
                {
                    GrB_Matrix_free (&C1) ;
                    GrB_Matrix_free (&C2) ;
                    OK (GrB_Matrix_new (&C1, GrB_FP64, nrows, ncols)) ;
                    OK (GrB_Matrix_new (&C2, GrB_FP64, nrows, ncols)) ;
                    OK (GrB_set (C1, GrB_COLMAJOR,
                        GrB_STORAGE_ORIENTATION_HINT)) ;
                    OK (GrB_set (C2, GrB_COLMAJOR,
                        GrB_STORAGE_ORIENTATION_HINT)) ;
                    OK (GrB_mxm (C1, M, NULL, semirings [s],
                        h_first ? H : F, h_first ? F : H, desc)) ;
                    OK (GrB_mxm (C2, M, NULL, semirings [s],
                        h_first ? G : F, h_first ? F : G, desc)) ;
                    OK (GrB_wait (C1, GrB_MATERIALIZE)) ;
                    OK (GrB_wait (C2, GrB_MATERIALIZE)) ;
                    GrB_Index nvals ;
                    OK (GrB_Matrix_nvals (&nvals, C1)) ;
                    if (m == 0) CHECK (nvals == 2*NF) ;
                    CHECK (GB_mx_isequal (C1, C2, 0)) ;
                }
            }
        }
    }

    //--------------------------------------------------------------------------
    // X = E'*G where E has no entries, then C = F'*X and C = X'*F
    //--------------------------------------------------------------------------

    // X has no entries but its hyperlist is the same as G, so all vectors in
    // its hyperlist are empty.  No pack method is used.

    OK (GrB_set (desc, GrB_DEFAULT, GrB_MASK)) ;
    OK (GrB_Matrix_new (&E, GrB_FP64, NROWS, NROWS)) ;
    OK (GrB_set (E, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_Matrix_new (&X, GrB_FP64, NROWS, NCOLS)) ;
    OK (GrB_set (X, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (X, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_mxm (X, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, E, G, desc)) ;
    OK (GrB_wait (X, GrB_MATERIALIZE)) ;
    OK (GrB_set (F, GxB_FULL, GxB_SPARSITY_CONTROL)) ;

    for (int x_first = 0 ; x_first <= 1 ; x_first++)
    {
        GrB_Index nvals ;
        GrB_Matrix_free (&C1) ;
        OK (GrB_Matrix_new (&C1, GrB_FP64, x_first ? NCOLS : NF,
            x_first ? NF : NCOLS)) ;
        OK (GrB_set (C1, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
        OK (GrB_mxm (C1, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64,
            x_first ? X : F, x_first ? F : X, desc)) ;
        OK (GrB_Matrix_nvals (&nvals, C1)) ;
        CHECK (nvals == 0) ;
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test78:  all tests passed\n\n") ;
}

