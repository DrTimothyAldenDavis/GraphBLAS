//------------------------------------------------------------------------------
// GB_mex_test74: test JIT error fallback
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// gb_test74_unop
//------------------------------------------------------------------------------

void gb_test74_unop (double *z, const double *x) ;
void gb_test74_unop (double *z, const double *x)
{
    (*z) = 2*(*x) ;
}

#define TEST74_UNOP_GOOD \
"void gb_test74_unop (double *z, const double *x)       \n" \
"{                                                      \n" \
"    (*z) = 2*(*x) ;  /* good op */                     \n" \
"}"

#define TEST74_UNOP_MANGLED \
"void gb_test74_unop_null (double *z, const double *x)  \n" \
"{                                                      \n" \
"    garbage_will_fail_to_compile = 43 ;                \n" \
"}"

#define TEST74_UNOP_OK \
"void gb_test74_unop_ok (double *z,                     \n" \
"                        const double *x)               \n" \
"{                                                      \n" \
"    (*z) = 2*(*x) ;  /* OK op (JIT is required) */     \n" \
"}"


#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&C1) ;             \
    GrB_Matrix_free (&C2) ;             \
    GrB_Matrix_free (&C3) ;             \
    GrB_Matrix_free (&C4) ;             \
    GrB_Matrix_free (&C5) ;             \
    GrB_Matrix_free (&C6) ;             \
    GrB_Matrix_free (&C7) ;             \
    GrB_UnaryOp_free (&op1) ;           \
    GrB_UnaryOp_free (&op2) ;           \
    GrB_UnaryOp_free (&op3) ;           \
    GrB_UnaryOp_free (&op4) ;           \
    GrB_UnaryOp_free (&op5) ;           \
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
    GrB_Matrix A = NULL, C1 = NULL, C2 = NULL, C3 = NULL, C4 = NULL, C5 = NULL,
        C6 = NULL, C7 = NULL ;
    GrB_UnaryOp op1 = NULL, op2 = NULL, op3 = NULL, op4 = NULL, op5 = NULL ;

    // ensure the JIT is on, turn on the burble, and fallback off
    int ctrl, burb, fall ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &fall, GxB_JIT_ERROR_FALLBACK)) ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &ctrl, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, false, GxB_JIT_ERROR_FALLBACK)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_ON, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;

    printf ("\n-------- lots of JIT compiler errors expected below:\n") ;

    // this op will always use the generic method (there is no source code)
    OK (GrB_UnaryOp_new (&op1, (GxB_unary_function) gb_test74_unop,
        GrB_FP64, GrB_FP64)) ;
    OK (GxB_print (op1, 5)) ;

    // this op can use the JIT, with a valid source code definition
    OK (GxB_UnaryOp_new (&op2, (GxB_unary_function) gb_test74_unop,
        GrB_FP64, GrB_FP64, "gb_test74_unop", TEST74_UNOP_GOOD)) ;
    OK (GxB_print (op2, 5)) ;

    // this method should work for now, but fail when the op is used if the
    // JIT error fallback is not enable.  It will punt to generic if the
    // fallback is enabled.
    OK (GxB_UnaryOp_new (&op3, (GxB_unary_function) gb_test74_unop,
        GrB_FP64, GrB_FP64, "gb_test74_unop_bad", TEST74_UNOP_MANGLED)) ;
    OK (GxB_print (op3, 5)) ;

    int expected = GxB_JIT_ERROR ;
    // this method should always fail, since the JIT is required to create
    // the function pointer
    ERR (GxB_UnaryOp_new (&op4, (GxB_unary_function) NULL,
        GrB_FP64, GrB_FP64, "gb_test74_unop_null", TEST74_UNOP_MANGLED)) ;
    CHECK (op4 == NULL) ;

    // the above failure turns off the JIT so turn it back on
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_ON, GxB_JIT_C_CONTROL)) ;

    // this should work fine, since the user function can be compiled
    OK (GxB_UnaryOp_new (&op5, (GxB_unary_function) NULL,
        GrB_FP64, GrB_FP64, "gb_test74_unop_ok", TEST74_UNOP_OK)) ;
    OK (GxB_print (op5, 5)) ;

    //------------------------------------------------------------------------
    // try to use the ops
    //------------------------------------------------------------------------

    // create the test problem
    OK (GB_mx_random_matrix (&A, false, false, 10, 10, 4, 1, false)) ;
    OK (GxB_print (A, 5)) ;

    OK (GrB_Matrix_new (&C1, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C2, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C3, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C4, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C5, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C6, GrB_FP64, 10, 10)) ;
    OK (GrB_Matrix_new (&C7, GrB_FP64, 10, 10)) ;

    OK (GrB_Matrix_apply (C1, NULL, NULL, op1, A, NULL)) ;
    OK (GrB_Matrix_apply (C2, NULL, NULL, op2, A, NULL)) ;
    OK (GxB_print (C1, 5)) ;

    OK (GB_mx_isequal (C1, C2, 0)) ;

    // ensure the default fallback is set off
    int fallback = 1 ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &fallback, GxB_JIT_ERROR_FALLBACK)) ;
    CHECK (fallback == 0) ;

    // op3 should fail since it contains a compiler error, and the fallback is
    // off
    ERR (GrB_Matrix_apply (C3, NULL, NULL, op3, A, NULL)) ;

    int control = -1 ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &control, GxB_JIT_C_CONTROL)) ;
    printf ("JIT control is now: %d, should be %d (GxB_JIT_LOAD)\n",
        control, GxB_JIT_LOAD) ;
    CHECK (control == GxB_JIT_LOAD) ;

    // the above failure turns off the JIT so turn it back on
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_ON, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &control, GxB_JIT_C_CONTROL)) ;
    printf ("JIT control is now: %d, should be %d (GxB_JIT_ON)\n",
        control, GxB_JIT_ON) ;
    CHECK (control == GxB_JIT_ON) ;

    // now enable the JIT fallback to generic
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 1, GxB_JIT_ERROR_FALLBACK)) ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &fallback, GxB_JIT_ERROR_FALLBACK)) ;
    CHECK (fallback == 1) ;

    // this will punt to generic and compute the right result
    printf ("\n\n============ compiler error with fallback to generic:\n") ;
    OK (GrB_Matrix_apply (C3, NULL, NULL, op3, A, NULL)) ;
    OK (GB_mx_isequal (C1, C3, 0)) ;

    // fallback should still be on
    fallback = 999 ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &fallback, GxB_JIT_ERROR_FALLBACK)) ;
    CHECK (fallback == 1) ;

    // the JIT should be set to LOAD because of the compiler error,
    // even though the call to GrB_Matrix_apply was succesful
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &control, GxB_JIT_C_CONTROL)) ;
    printf ("JIT control is now: %d, should be %d (GxB_JIT_LOAD)\n",
        control, GxB_JIT_LOAD) ;
    CHECK (control == GxB_JIT_LOAD) ;

    // this will punt to generic without trying to compile, regardless of
    // the fallback setting, since the JIT compiler is disabled.
    printf ("\n\n============ compiler turned off so always use generic:\n") ;
    OK (GrB_Matrix_apply (C4, NULL, NULL, op3, A, NULL)) ;
    OK (GB_mx_isequal (C1, C4, 0)) ;

    // JIT is off so this should still punt to generic
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 0, GxB_JIT_ERROR_FALLBACK)) ;
    OK (GrB_Matrix_apply (C5, NULL, NULL, op3, A, NULL)) ;
    OK (GB_mx_isequal (C1, C5, 0)) ;

    // turn the JIT back on and try using op5, which requires the JIT
    printf ("\n\n============ op5 with the JIT turned on:\n") ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_OFF, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Matrix_apply (C6, NULL, NULL, op5, A, NULL)) ;
    OK (GB_mx_isequal (C1, C6, 0)) ;

    printf ("\n\n============ op5 with the JIT turned on:\n") ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_JIT_ON, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Matrix_apply (C7, NULL, NULL, op5, A, NULL)) ;
    OK (GB_mx_isequal (C1, C7, 0)) ;

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    // restore the original settings
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, fall, GxB_JIT_ERROR_FALLBACK)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, ctrl, GxB_JIT_C_CONTROL)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\n-------- lots of JIT compiler errors expected above.\n") ;
    printf ("\nGB_mex_test74:  all tests passed\n\n") ;
}

