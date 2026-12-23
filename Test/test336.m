function test336
%TEST336 test GxB_resize with empty matrices

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

rng ('default') ;

fprintf ('\n-------------- GrB_resize\n') ;

[~, ~, ~, types, ~, ~] = GB_spec_opsall ;
types = types.all ;

% resize a matrix with no entries
fprintf ('\nno entries ') ;
clear A
A.class = 'double' ;
for nrows_old = [1 2 11]
    for ncols_old = [1 2 11]
        A.matrix = sparse (nrows_old, ncols_old) ;
        for A_is_csc = 0:1
            A.is_csc = A_is_csc ;
            for sparsity = [1 2]
                A.sparsity = sparsity ;
                for p_is_32 = [false true]
                    A.p_is_32 = p_is_32 ;
                    fprintf ('.') ;
                    for nrows_new = [1 2 20]
                        for ncols_new = [1 2 20]
                            C1 = GB_spec_resize (A, nrows_new, ncols_new) ;
                            C2 = GB_mex_resize  (A, nrows_new, ncols_new) ;
                            GB_spec_compare (C1, C2, 0) ;
                        end
                    end
                end
            end
        end
    end
end

fprintf ('\ntest336: all tests passed\n') ;
