function test148
%TEST148 eWiseAdd and eWiseMult with aliases

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

fprintf ('test148 ---------------eWiseAdd and eWiseMult with alias\n') ;

rng ('default') ;

n = 5 ;
C = sprand (n, n, 0.5) ;
A = sprand (n, n, 0.5) ;
M = sprand (n, n, 0.5) ;

C0 = C + A + A ;
C1 = GB_mex_Matrix_eWiseAdd (C, [ ], 'plus', 'plus', A, A, [ ]) ;
assert (norm (C0 - C1.matrix, 1) < 1e-12) ;

C2 = GB_mex_ewise_alias2 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

C0 = C + A ;
C2 = GB_mex_ewise_alias1 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

C2 = GB_mex_ewise_alias3 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

clear C A
C.matrix = sparse (rand (n)) ;
C.sparsity = 8 ;
A.matrix = sparse (rand (n)) ;
A.sparsity = 8 ;

C0 = C.matrix + A.matrix + A.matrix ;
C1 = GB_mex_Matrix_eWiseAdd (C, [ ], 'plus', 'plus', A, A, [ ]) ;
assert (norm (C0 - C1.matrix, 1) < 1e-12) ;

C2 = GB_mex_ewise_alias2 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

C0 = C.matrix + A.matrix ;
C2 = GB_mex_ewise_alias1 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

C2 = GB_mex_ewise_alias3 (C, 'plus', A, [ ]) ;
assert (norm (C0 - C2.matrix, 1) < 1e-12) ;

desc = struct ('mask', 'structural') ;

C1 = GB_mex_Matrix_eWiseAdd (C, M, [ ], 'plus', M, M, desc) ;
C2 = GB_mex_ewise_alias4 (C, M, 'plus', desc) ;
assert (norm (C1.matrix - C2.matrix, 1) < 1e-12) ;

clear M
M.matrix = sparse (true (n)) ;
M.sparsity = 8 ;
C1 = GB_mex_Matrix_eWiseAdd (C, M, [ ], 'plus', M, M, desc) ;
C2 = GB_mex_ewise_alias4 (C, M, 'plus', desc) ;
assert (norm (C1.matrix - C2.matrix, 1) < 1e-12) ;

% #define USAGE "C = GB_mex_ewise_alias5 (C, M, op, A, desc)"

C1 = GB_mex_Matrix_eWiseAdd (C, M, [ ], 'plus', A, M, desc) ;
C2 = GB_mex_ewise_alias5 (C, M, 'plus', A, desc) ;
assert (norm (C1.matrix - C2.matrix, 1) < 1e-12) ;

% C<M> = A+M
clear A
A.matrix = sparse (rand (n)) ;
A.sparsity = 8 ;
clear M
M = sprand (n, n, 0.05) ;
C1 = GB_mex_Matrix_eWiseAdd (C, M, [ ], 'plus', A, M, desc) ;
C2 = GB_mex_ewise_alias5 (C, M, 'plus', A, desc) ;
assert (norm (C1.matrix - C2.matrix, 1) < 1e-12) ;

% C<M> = M+A
C1 = GB_mex_Matrix_eWiseAdd (C, M, [ ], 'plus', M, A, desc) ;
C2 = GB_mex_ewise_alias6 (C, M, 'plus', A, desc) ;
assert (norm (C1.matrix - C2.matrix, 1) < 1e-12) ;

% C<M,replace> = A.*B and C = A.*B, where C is hypersparse and aliased with A,
% B, and/or M
clear C A M
desc = struct ('outp', 'replace') ;
for n = [50 100 200 400 1000]
    C.matrix = sparse (1:5:n, 1:5:n, 1:5:n, n, n) ;
    C.sparsity = 1 ;        % hypersparse
    A.matrix = sparse (1:n, 1:n, 2, n, n) ;
    A.sparsity = 2 ;        % sparse
    M.matrix = sparse (ones (n)) ;
    M.sparsity = 8 ;        % full
    for k = 0:11
        % M1, A1, and B1 are for GB_spec_*; M2, A2, and B2 are the same
        % matrices for GB_mex_*, where 'C' is an alias for C itself
        A1 = A ; A2 = A ;
        if (bitand (k, 1))
            A1 = C ; A2 = 'C' ;
        end
        B1 = A ; B2 = A ;
        if (bitand (k, 2))
            B1 = C ; B2 = 'C' ;
        end
        switch (floor (k/4))
            case 0
                M1 = M ; M2 = M ;
            case 1
                M1 = C ; M2 = 'C' ;
            case 2
                M1 = [ ] ; M2 = [ ] ;
        end
        C1 = GB_spec_Matrix_eWiseMult (C, M1, [ ], 'times', A1, B1, desc) ;
        C2 = GB_mex_ewise_alias7 (C, M2, 'times', A2, B2, desc) ;
        GB_spec_compare (C1, C2) ;
    end
end

fprintf ('test148: all tests passed\n') ;
