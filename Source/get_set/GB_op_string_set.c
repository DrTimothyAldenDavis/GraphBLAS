//------------------------------------------------------------------------------
// GB_op_string_set: set the name or defn of an operator
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "get_set/GB_get_set.h"

GrB_Info GB_op_string_set
(
    GB_Operator op,
    char * value,
    int field
)
{ 

    GB_Opcode opcode = op->opcode ;
    bool user_defined = (opcode == GB_USER_unop_code) ||
        (opcode == GB_USER_idxunop_code) ||
        (opcode == GB_USER_binop_code) ||
        (opcode == GB_USER_idxbinop_code) ;

    // Built-in ops can have NULL types: the positional IndexUnaryOps have no
    // xtype, and GxB_IGNORE_DUP has none at all.  GB_op_or_type_string_set
    // rejects every built-in op, but jitable is computed before it is called.
    bool jitable =
        (op->ztype == NULL || op->ztype->hash != UINT64_MAX) &&
        (op->xtype == NULL || op->xtype->hash != UINT64_MAX) &&
        (op->ytype == NULL || op->ytype->hash != UINT64_MAX) &&
        (op->theta_type == NULL || op->theta_type->hash != UINT64_MAX) ;

    int header_arena = GB_arena (op->header_mem) ;

    return (GB_op_or_type_string_set (user_defined, jitable, value, field,
        &(op->user_name), &(op->user_name_mem),
        op->name, &(op->name_len), &(op->defn), &(op->defn_mem),
        &(op->hash), header_arena)) ;
}

