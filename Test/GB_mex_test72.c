//------------------------------------------------------------------------------
// GB_mex_test72: test accuracy of complex expm1 and log1p
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GxB_EXPM1 and GxB_LOG1P on complex values, against the textbook formulas
// evaluated in double precision (accurate near 0, where expm1(z) and log1p(z)
// are about z):
//
//   expm1(x + iy) = expm1(x) cos(y) - 2 sin(y/2)^2 + i exp(x) sin(y)
//   log1p(x + iy) = log1p(2x + x^2 + y^2) / 2 + i atan2(y, 1 + x)
//
// Prints the relative error of each part; fails if a part is off by more
// than a few ulp (1e-14 relative for FC64, 1e-6 for FC32).
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// rel: compute relative error
//------------------------------------------------------------------------------

static double rel (double got, double want)
{
    return (want == 0) ? fabs (got) : (fabs (got - want) / fabs (want)) ;
}

//------------------------------------------------------------------------------
// GB_mex_test72 mexFuncion
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Vector_free (&v) ;      \
    GrB_Vector_free (&w) ;      \
}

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
    GrB_Vector v = NULL, w = NULL ;

    //--------------------------------------------------------------------------
    // run the tests
    //--------------------------------------------------------------------------

    // test cases
    double zs[5][2] = {
        {1e-10, 1e-10},
        {1e-5, -1e-5},
        {-3e-4, 2e-3},
        {1e-3, 0.5},
        {2.2250738585072014e-308, 5.562684646268003e-309}};

    int bad = 0 ;

    for (int fc32 = 0 ; fc32 < 2 ; fc32++)
    {

        // select the type and tolerance
        GrB_Type type = fc32 ? GxB_FC32 : GxB_FC64 ;
        double tol = fc32 ? 1e-6 : 1e-14 ;

        for (int op = 0 ; op < 2 ; op++)
        {

            // select the operator to test
            GrB_UnaryOp f = op == 0 ? (fc32 ? GxB_EXPM1_FC32 : GxB_EXPM1_FC64)
                                    : (fc32 ? GxB_LOG1P_FC32 : GxB_LOG1P_FC64) ;

            for (int k = 0 ; k < (fc32 ? 4 : 5) ; k++)
            {
                double x = zs[k][0] ;
                double y = zs[k][1] ;
                double gr, gi ;
                if (fc32)
                {
                    x = (float) x ;
                    y = (float) y ;
                }
                OK (GrB_Vector_new (&v, type, 1)) ;
                OK (GrB_Vector_new (&w, type, 1)) ;
                if (fc32)
                {
                    GxB_FC32_t e ;
                    OK (GxB_Vector_setElement_FC32 (v,
                        GxB_CMPLXF ((float) x, (float) y), 0)) ;
                    OK (GrB_Vector_apply (w, NULL, NULL, f, v, NULL)) ;
                    OK (GxB_Vector_extractElement_FC32 (&e, w, 0)) ;
                    gr = crealf (e) ;
                    gi = cimagf (e) ;
                }
                else
                {
                    GxB_FC64_t e ;
                    OK (GxB_Vector_setElement_FC64 (v, GxB_CMPLX (x, y), 0)) ;
                    OK (GrB_Vector_apply (w, NULL, NULL, f, v, NULL)) ;
                    OK (GxB_Vector_extractElement_FC64 (&e, w, 0)) ;
                    gr = creal (e) ;
                    gi = cimag (e) ;
                }
                double re, im ;
                if (op == 0)
                {
                    re = expm1 (x) * cos (y) - 2 * pow (sin (y / 2), 2) ;
                    im = exp (x) * sin (y) ;
                }
                else
                {
                    re = log1p (2 * x + x * x + y * y) / 2 ;
                    im = atan2 (y, 1 + x) ; 
                }
                double er = rel (gr, re) ;
                double ei = rel (gi, im) ;
                bool this_bad = (er > tol || ei > tol) ;
                printf ("%s %s (%-.3g%+.3gi):\n   real %.17g (want %.17g, "
                    "rel err %.1e),\n   imag rel err %.1e%s\n",
                   fc32 ? "FC32" : "FC64", op ? "log1p" : "expm1",
                   x, y, gr, re, er, ei, this_bad ? "  BAD" : " OK") ;
                bad |= this_bad ;
                FREE_ALL ;
            }
        }
    }

    CHECK (bad == 0) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

