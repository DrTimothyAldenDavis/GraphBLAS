function test339
%TEST339 test kron with A and B of smaller types than the operator inputs

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

% In v10.5.3 and earlier, the generic kernel for GrB_kronecker typecasted the
% entries of A and B into buffers sized for the types of A and B, not for the
% input types of the operator.  Only a build with -fsanitize=address detects it
% reliably.

fprintf ('test339 --------------- kron with typecasting, generic kernel\n') ;

rng ('default') ;

% This test must use the generic kernel (see testall.m)
% save_jit = GB_mex_jit_control ;
% GB_mex_jit_control (0) ;

am = 5 ;
an = 3 ;
bm = 4 ;
bn = 2 ;

op.opname = 'times' ;
op.optype = 'int64' ;
C.matrix = sparse (am * bm, an * bn) ;
C.class = 'int64' ;

for iso = 0:1

    A.matrix = sparse (round (10 * sprandn (am, an, 0.5))) ;
    B.matrix = sparse (round (10 * sprandn (bm, bn, 0.5))) ;
    if (iso)
        A.matrix = spones (A.matrix) ;
        B.matrix = 3 * spones (B.matrix) ;
    end
    A.iso = (iso == 1) ;
    B.iso = (iso == 1) ;

    for atype = { 'logical', 'int8', 'int16', 'int64' }
        A.class = atype {1} ;
        for btype = { 'logical', 'int8', 'int16', 'int64' }
            B.class = btype {1} ;
            C1 = GB_spec_kron (C, [ ], [ ], op, A, B, [ ]) ;
            C2 = GB_mex_kron  (C, [ ], [ ], op, A, B, [ ]) ;
            GB_spec_compare (C1, C2) ;
        end
    end
end

% GB_mex_jit_control (save_jit) ;

fprintf ('test339: all tests passed\n') ;
