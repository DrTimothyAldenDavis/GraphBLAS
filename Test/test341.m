function test341
%TEST341 dot product with positional ops, and A and/or B hypersparse

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

% In v10.5.3 and earlier, GB_AxB_dot2 replaced a hypersparse A or B with a
% smaller sparse matrix that holds just its non-empty vectors.  The multiply
% operator was then given the position of a vector in the hyperlist, not its
% index.  As a result, FIRSTI was wrong if A was hypersparse, SECONDJ was wrong
% if B was hypersparse, and so were user-defined index binary operators.

% The expected results are computed by GB_spec_mxm, which does not use GrB_mxm.

fprintf ('test341 --------------- dot product, hypersparse, positional ops\n') ;

rng ('default') ;

save_jit = GB_mex_jit_control ;
save_factory = GB_mex_factory_control ;

% C is m-by-n.  A has 2 non-empty rows and B has 2 non-empty columns, so that
% A and B, and their transposes, are hypersparse by default.
m = 34 ;
s = 3 ;
n = 36 ;
Few_A = sparse (m, s) ;
Few_A ([9 21], :) = [1 2 0 ; 0 3 4] ;
Few_B = sparse (s, n) ;
Few_B (:, [6 24]) = [5 6 0 ; 7 8 9]' ;
Full_A = sparse (1 + rand (m, s)) ;
Full_B = sparse (1 + rand (s, n)) ;

% A, B, and [A.sparsity B.sparsity], with 1: hypersparse, 2: sparse, 8: full
inputs = {
    Few_A , Few_B , [1 1 ; 1 2 ; 2 1 ; 2 2]
    Few_A , Full_B, [1 8 ; 2 8]
    Full_A, Few_B , [8 1 ; 8 2] } ;

% The result of the ANY monoid is unique if the multiply operator is FIRSTI or
% SECONDJ, since the result does not depend on k.
semirings = {
    'plus', 'firsti'  , 'int64'
    'plus', 'firsti1' , 'int32'
    'plus', 'firstj'  , 'int64'
    'plus', 'firstj1' , 'int32'
    'plus', 'secondi' , 'int64'
    'plus', 'secondi1', 'int32'
    'plus', 'secondj' , 'int64'
    'plus', 'secondj1', 'int32'
    'any' , 'firsti1' , 'int64'
    'any' , 'secondj' , 'int32' } ;

% M.sparsity, and the mask descriptor; 0: no mask
masks = {
    0, 'default'
    4, 'default'                    % C<M>=A*B, M bitmap
    4, 'complement'                 % C<!M>=A*B, M bitmap
    2, 'structural complement'      % C<!M,struct>=A*B, M sparse
    2, 'default' } ;                % C<M>=A*B, M sparse, using dot3

% factory kernels, JIT or PreJIT kernels, and generic kernels.  When not in use,
% the JIT is paused, not turned off, so that its kernels remain loaded.
factory_controls = [1 0 0] ;
jit_controls     = [1 4 1] ;

M_matrix = spones (sprand (m, n, 0.5)) ;
M_matrix (9, 6) = 1 ;               % C(9,6) and C(21,24) are in the mask,
M_matrix (21, 24) = 1 ;
M_matrix (9, 24) = 0 ;              % but C(9,24) and C(21,6) are not
M_matrix (21, 6) = 0 ;

for k1 = 1:size (inputs, 1)

    clear A B C M
    A.matrix = inputs {k1,1} ;
    B.matrix = inputs {k1,2} ;
    sparsities = inputs {k1,3} ;
    C.matrix = sparse (m, n) ;

    % each case is a choice of the formats of A, B, and C
    [formats, k] = ndgrid (0:7, 1:size (sparsities, 1)) ;
    cases = [bitand(formats(:),1) bitand(formats(:),2) bitand(formats(:),4)] ;
    cases = [(cases ~= 0) sparsities(k(:),:)] ;

    % built-in positional operators
    for k2 = 1:size (semirings, 1)

        semiring.add      = semirings {k2,1} ;
        semiring.multiply = semirings {k2,2} ;
        semiring.class    = semirings {k2,3} ;
        C.class = semiring.class ;

        for k3 = 1:size (masks, 1)

            M = [ ] ;
            if (masks {k3,1} > 0)
                M = struct ('matrix', M_matrix, 'sparsity', masks {k3,1}) ;
            end
            desc = struct ('mask', masks {k3,2}) ;

            % the expected result
            C1 = GB_spec_mxm (C, M, [ ], semiring, A, B, desc) ;

            for c = cases'
                C.is_csc   = c (1) ;
                A.is_csc   = c (2) ;
                B.is_csc   = c (3) ;
                A.sparsity = c (4) ;
                B.sparsity = c (5) ;
                for method = { 'dot', 'default' }
                    desc.axb = method {1} ;
                    for control = 1:3
                        if (control > 1 && isequal (method {1}, 'default'))
                            % the choice of method does not depend on this
                            continue
                        end
                        if (control == 2 && ~(any (k2 == [2 7]) ...
                            && any (k3 == [1 3])))
                            % limit the # of JIT kernels to compile
                            continue
                        end
                        GB_mex_factory_control (factory_controls (control)) ;
                        GB_mex_jit_control (jit_controls (control)) ;
                        C2 = GB_mex_mxm (C, M, [ ], semiring, A, B, desc) ;
                        GB_spec_compare (C1, C2) ;
                    end
                end
            end
        end
        fprintf ('.') ;
    end

    % user-defined index binary operators, with no mask
    for mult = { 'firsti', 'firsti1', 'firstj', 'firstj1', ...
                 'secondi', 'secondi1', 'secondj', 'secondj1' }

        semiring.add      = 'plus' ;
        semiring.multiply = mult {1} ;
        semiring.class    = 'int64' ;
        C.class = 'int64' ;

        % the expected result
        C1 = GB_spec_mxm (C, [ ], [ ], semiring, A, B, [ ]) ;

        for c = cases'
            A.is_csc   = c (2) ;
            B.is_csc   = c (3) ;
            A.sparsity = c (4) ;
            B.sparsity = c (5) ;
            for method = [7083 0]                   % dot, default
                for control = 2:3
                    if (control == 2 && method == 0)
                        % limit the # of JIT kernels to compile
                        continue
                    end
                    GB_mex_factory_control (factory_controls (control)) ;
                    GB_mex_jit_control (jit_controls (control)) ;
                    C2 = GB_mex_AxB_idx (A, B, 0, 0, method, c (1), ...
                        0, 'plus', mult {1}) ;
                    GB_spec_compare (C1, C2) ;
                end
            end
        end
        fprintf ('.') ;
    end
end

GB_mex_factory_control (save_factory) ;
GB_mex_jit_control (save_jit) ;

fprintf ('\ntest341: all tests passed\n') ;
