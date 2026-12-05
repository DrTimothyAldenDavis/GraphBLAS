//------------------------------------------------------------------------------
// GB_mex_test69: setting the string in a build-in positional op
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier, GrB_IndexUnaryOp_set_String crashes on a
// built-in positional op (GrB_TRIL, GrB_ROWINDEX_INT64, ...), for any field,
// and GrB_BinaryOp_set_String crashes on GxB_IGNORE_DUP.  Setting a string on
// any other built-in op returns GrB_INVALID_VALUE.
//
// All four op set_String methods call GB_op_string_set
// (Source/get_set/GB_op_string_set.c, the same since v9.0.0), which computes
// in v10.5.3 and earlier:
//
//      bool jitable =
//          (op->ztype->hash != UINT64_MAX) &&                  // line 27
//          (op->xtype->hash != UINT64_MAX) &&                  // line 28
//          (op->ytype == NULL || op->ytype->hash != UINT64_MAX) && ...
//
// before GB_op_or_type_string_set refuses every built-in op and checks the
// field.  The positional IndexUnaryOps have xtype NULL (they do not read
// A(i,j)), and GxB_IGNORE_DUP has every type NULL, so line 28 (or 27) reads
// through a NULL pointer.  ytype and theta_type are already checked for NULL.
// The positional unary and binary ops (GxB_POSITIONI_INT64, GxB_FIRSTI_INT64)
// have all their types, so they return GrB_INVALID_VALUE like any built-in.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

typedef enum { UNOP, BINOP, IDXUNOP } kind_t ;

typedef struct
{
    const char *what ;
    kind_t kind ;
    void *op ;          // NULL: a new user-defined IndexUnaryOp
    int field ;
    GrB_Info expected ;
}
case_t ;

#define NCASES_MAX 32
static case_t cases [NCASES_MAX] ;
static int ncases = 0 ;

//------------------------------------------------------------------------------
// add: add a test case
//------------------------------------------------------------------------------

static void add (const char *what, kind_t kind, void *op, int field,
    GrB_Info expected)
{
    cases [ncases++] = (case_t) { what, kind, op, field, expected } ;
}

//------------------------------------------------------------------------------
// my_tril: user-defined positional op
//------------------------------------------------------------------------------

static void my_tril (bool *z, const void *x, GrB_Index i, GrB_Index j,
    const int64_t *y)
{
    (void) x ;
    (*z) = ((int64_t) j <= (int64_t) i + (*y)) ;
}

//------------------------------------------------------------------------------
// field_name: return the name of a field 
//------------------------------------------------------------------------------

static const char *field_name (int field)
{
    switch (field)
    {
        case GrB_NAME : return ("GrB_NAME") ;
        case GxB_JIT_C_NAME : return ("GxB_JIT_C_NAME") ;
        case GxB_JIT_C_DEFINITION : return ("GxB_JIT_C_DEFINITION") ;
        default : return ("999 (no such field)") ;
    }
}

//------------------------------------------------------------------------------
// child: run a test case
//------------------------------------------------------------------------------

// sets a string on one op and check if the result is expected

#undef  FREE_ALL
#define FREE_ALL                                        \
{                                                       \
    GrB_IndexUnaryOp_free (&op_new) ;                   \
}

static void child (const case_t *c)
{
    GrB_Info info ;
    GrB_IndexUnaryOp op_new = NULL ;

    char value [ ] = "renamed" ;
    switch (c->kind)
    {
        case UNOP :
            info = GrB_UnaryOp_set_String ((GrB_UnaryOp) c->op, value,
                c->field) ;
            break ;
        case BINOP :
            info = GrB_BinaryOp_set_String ((GrB_BinaryOp) c->op, value,
                c->field) ;
            break ;
        default :
        {
            GrB_IndexUnaryOp op = (GrB_IndexUnaryOp) c->op ;
            if (op == NULL)
            {
                // create the op
                OK (GrB_IndexUnaryOp_new (&op_new, 
                    (GxB_index_unary_function) my_tril,
                    GrB_BOOL, GrB_FP64, GrB_INT64)) ;
                op = op_new ;
            }
            info = GrB_IndexUnaryOp_set_String (op, value, c->field) ;
            break ;
        }
    }
    printf ("returned: %d, expected: %d\n", (int) info, c->expected) ;
    FREE_ALL ;
    CHECK (info == c->expected) ;
}

//------------------------------------------------------------------------------
// print the version of the library
//------------------------------------------------------------------------------

static void print_version (void)
{
    int ver [3] = { 0, 0, 0 } ;
    GrB_init (GrB_NONBLOCKING) ;
    GrB_get (GrB_GLOBAL, &ver [0], GrB_LIBRARY_VER_MAJOR) ;
    GrB_get (GrB_GLOBAL, &ver [1], GrB_LIBRARY_VER_MINOR) ;
    GrB_get (GrB_GLOBAL, &ver [2], GrB_LIBRARY_VER_PATCH) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d; set_String (op, \"renamed\", "
        "field)\n", ver [0], ver [1], ver [2]) ;
    fflush (stdout) ;
}

//------------------------------------------------------------------------------
// GB_mex_test69 mexFunction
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

    //--------------------------------------------------------------------------
    // create the test cases
    //--------------------------------------------------------------------------

    // the bug: positional IndexUnaryOps (xtype NULL)
    add ("GrB_TRIL", IDXUNOP, GrB_TRIL, GrB_NAME, GrB_INVALID_VALUE) ;
    add ("GrB_TRIL", IDXUNOP, GrB_TRIL, GxB_JIT_C_NAME, GrB_INVALID_VALUE) ;
    add ("GrB_TRIL", IDXUNOP, GrB_TRIL, GxB_JIT_C_DEFINITION,
        GrB_INVALID_VALUE) ;
    add ("GrB_TRIL", IDXUNOP, GrB_TRIL, 999, GrB_INVALID_VALUE) ;
    struct { const char *name ; GrB_IndexUnaryOp op ; } pos [ ] =
    {
        { "GrB_TRIU", GrB_TRIU },
        { "GrB_DIAG", GrB_DIAG },
        { "GrB_OFFDIAG", GrB_OFFDIAG },
        { "GrB_COLLE", GrB_COLLE },
        { "GrB_COLGT", GrB_COLGT },
        { "GrB_ROWLE", GrB_ROWLE },
        { "GrB_ROWGT", GrB_ROWGT },
        { "GrB_ROWINDEX_INT32", GrB_ROWINDEX_INT32 },
        { "GrB_ROWINDEX_INT64", GrB_ROWINDEX_INT64 },
        { "GrB_COLINDEX_INT32", GrB_COLINDEX_INT32 },
        { "GrB_COLINDEX_INT64", GrB_COLINDEX_INT64 },
        { "GrB_DIAGINDEX_INT32", GrB_DIAGINDEX_INT32 },
        { "GrB_DIAGINDEX_INT64", GrB_DIAGINDEX_INT64 },
    } ;
    for (int k = 0 ; k < (int) (sizeof (pos) / sizeof (pos [0])) ; k++)
    {
        add (pos [k].name, IDXUNOP, pos [k].op, GrB_NAME, GrB_INVALID_VALUE) ;
    }

    // GxB_IGNORE_DUP (ztype, xtype and ytype NULL)
    add ("GxB_IGNORE_DUP", BINOP, GxB_IGNORE_DUP, GrB_NAME,
        GrB_INVALID_VALUE) ;

    // controls: built-in ops with all their types, and a user-defined op
    add ("GrB_VALUEEQ_INT64 (control)", IDXUNOP, GrB_VALUEEQ_INT64, GrB_NAME,
        GrB_INVALID_VALUE) ;
    add ("GxB_POSITIONI_INT64 (control)", UNOP, GxB_POSITIONI_INT64,
        GrB_NAME, GrB_INVALID_VALUE) ;
    add ("GxB_FIRSTI_INT64 (control)", BINOP, GxB_FIRSTI_INT64, GrB_NAME,
        GrB_INVALID_VALUE) ;
    add ("user-defined IndexUnaryOp (control)", IDXUNOP, NULL, GrB_NAME,
        GrB_SUCCESS) ;

    print_version ( ) ;

    //--------------------------------------------------------------------------
    // run the tests
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < ncases ; k++)
    {
        printf ("%-38s %-22s ", cases [k].what, field_name (cases [k].field)) ;
        child (&cases [k]) ;
    }

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

