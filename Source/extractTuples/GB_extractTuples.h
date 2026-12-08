//------------------------------------------------------------------------------
// GB_extractTuples.h: definitions for GB_extractTuples and related methods
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#ifndef GB_EXTRACTTUPLES_H
#define GB_EXTRACTTUPLES_H

#include "GB.h"

GrB_Info GB_extract_vector_list // extract vector list from a matrix
(
    // output:
    void *J,                    // size nnz(A) or more
    // input:
    bool is_32,                 // if true, J is 32-bit; else 64-bit
    const GrB_Matrix A,
    const int data_arena,       // arena for workspace
    GB_Werk Werk
) ;

GrB_Info GB_extractTuples       // extract all tuples from a matrix
(
    void *I_out,                // array for returning row indices of tuples
    int I_out_arena,            // arena of I_out (-1 if not known)
    bool I_is_32_out,           // if true, I is 32-bit; else 64 bit
    void *J_out,                // array for returning col indices of tuples
    int J_out_arena,            // arena of J_out (-1 if not known)
    bool J_is_32_out,           // if true, J is 32-bit; else 64 bit
    void *X,                    // array for returning values of tuples
    int X_arena,                // arena of X (-1 if not known)
    uint64_t *p_nvals,          // I,J,X size on input; # tuples on output
    const GrB_Type xtype,       // type of array X
    const GrB_Matrix A,         // matrix to extract tuples from
    const int data_arena,       // arena for workspace
    GB_Werk Werk
) ;

GrB_Info GB_extractTuples_prep
(
    GrB_Vector V,               // an output vector for I, J, or X
    uint64_t nvals,             // # of values V must hold
    const GrB_Type vtype        // desired type of V
) ;

#endif

