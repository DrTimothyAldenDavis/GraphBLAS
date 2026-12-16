function test235
%TEST235 test GxB_eWiseUnion and GrB_eWiseAdd

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

[~, ~, ~, types, ~, ~] = GB_spec_opsall ;
types = types.all ;

fprintf ('test235 -----------GxB_eWiseUnion and GrB_eWiseAdd\n') ;

m = 200 ;
n = 200 ;

rng ('default') ;

A = GB_spec_random (m, n, 0.1) ; A.sparsity_control = 1 ;
B = GB_spec_random (m, n, 0.1) ; B.sparsity_control = 1 ;
C = sparse (m,n) ;

plus.opname = 'plus' ;
plus.optype = 'double' ;
tol = 1e-12 ;

C1 = GB_mex_Matrix_eWiseAdd  (C, [ ], [ ], plus, A, B, [ ]) ;
C2 = GB_spec_Matrix_eWiseAdd (C, [ ], [ ], plus, A, B, [ ]) ;
GB_spec_compare (C1, C2, 0, tol) ;

C1 = GB_mex_Matrix_eWiseUnion  (C, [ ], [ ], plus, A, 1, B, 2, [ ]) ;
C2 = GB_spec_Matrix_eWiseUnion (C, [ ], [ ], plus, A, 1, B, 2, [ ]) ;
GB_spec_compare (C1, C2, 0, tol) ;

%-------------------------------------------------------------------------------
% typecasting of entries in just A or just B, when A or B is transposed
%-------------------------------------------------------------------------------

% An entry in A but not B is typecasted directly to the ztype of the operator,
% not to the xtype first.  The two differ for (bool) 0.5, which is true, and
% (bool) ((int32) 0.5), which is false.  The result must not depend on whether
% A or B is transposed, by the descriptor or because its format is not the
% same as the format of C.

m = 20 ;
clear A B C
C.matrix = sparse (m,m) ;
C.class = 'int32' ;
C.is_csc = true ;
A.matrix = abs (sprand (m, m, 0.3)) ;
A.class = 'double' ;
B.matrix = abs (sprand (m, m, 0.3)) ;
B.class = 'single' ;
dtn = struct ('inp0', 'tran') ;
dnt = struct ('inp1', 'tran') ;
dtt = struct ('inp0', 'tran', 'inp1', 'tran') ;

op.optype = 'int32' ;
for opname = { 'gt', 'le', 'plus' }
    op.opname = opname {1} ;
    for sparsity_control = [2 4]    % sparse, bitmap
        A.sparsity = sparsity_control ;
        B.sparsity = sparsity_control ;
        for A_is_csc = [false true]
            A.is_csc = A_is_csc ;
            for B_is_csc = [false true]
                B.is_csc = B_is_csc ;
                for desc = { [ ], dtn, dnt, dtt }
                    d = desc {1} ;
                    C1 = GB_mex_Matrix_eWiseAdd  (C, [ ], [ ], op, A, B, d) ;
                    C2 = GB_spec_Matrix_eWiseAdd (C, [ ], [ ], op, A, B, d) ;
                    GB_spec_compare (C1, C2) ;
                end
            end
        end
    end
end

fprintf ('\ntest235: all tests passed\n') ;

