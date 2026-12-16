//------------------------------------------------------------------------------
// GB_dup.h: definitions for GB_dup*
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#ifndef GB_DUP_H
#define GB_DUP_H

GrB_Info GB_dup             // make an exact copy of a matrix
(
    GrB_Matrix *Chandle,    // handle of output matrix to create
    const GrB_Matrix A,     // input matrix to copy
    const int header_arena,
    const int data_arena,
    GB_Werk Werk
) ;

// The controls of C (its sparsity control, hyper and bitmap switches, integer
// hints, and no_hyper_hash setting) and its user_name are set by
// GB_dup_worker according to its controls parameter:

typedef enum                    // input parameter to GB_dup_worker
{
    GB_DUP_CONTROLS_DEFAULT = 0,    // use the defaults; C is NULL on input, or
                                    // a new header from GB_matrix_header_new
    GB_DUP_CONTROLS_FROM_A = 1,     // copy the controls and name of A
    GB_DUP_CONTROLS_KEEP_C = 2      // keep the controls and name of the
                                    // existing matrix C
}
GB_dup_controls ;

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
) ;

#endif

