function test245
%TEST245 test colscale (A*D) and rowscale (D*B) with complex types

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

rng ('default') ;

n = 30 ;
A = GB_spec_random (n, n, 0.05, 256, 'double complex') ;

D.matrix = speye (n) ;
D.class = 'double complex' ;
D.pattern = logical (spones (D.matrix)) ;

dnn = struct ;
dtn = struct ('inp0', 'tran') ;
dnt = struct ('inp1', 'tran') ;
dtt = struct ('inp0', 'tran', 'inp1', 'tran') ;

Cin.matrix = sparse (n,n) ;
Cin.pattern = logical (sparse (n,n)) ;
Cin.class = 'double complex' ;

semiring.add = 'plus' ;
semiring.class = 'double complex' ;
semiring.multiply = 'times' ;

tol = 1e-12 ;

% GB_mex_burble (1) ;

for k = [false true]
    GB_builtin_complex_set (k) ;

    C1 = A.matrix*D.matrix ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, A, D, [ ]) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (A.matrix).'*(D.matrix).' ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, A, D, dtt) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (A.matrix)*(D.matrix).' ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, A, D, dnt) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (A.matrix).'*(D.matrix) ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, A, D, dtn) ;
    GB_spec_compare (C1, C2, 0, tol) ;


    C1 = (D.matrix)*(A.matrix) ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, D, A, [ ]) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (D.matrix).'*(A.matrix).' ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, D, A, dtt) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (D.matrix)*(A.matrix).' ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, D, A, dnt) ;
    GB_spec_compare (C1, C2, 0, tol) ;

    C1 = (D.matrix).'*(A.matrix) ;
    C2 = GB_mex_mxm  (Cin, [ ], [ ], semiring, D, A, dtn) ;
    GB_spec_compare (C1, C2, 0, tol) ;

end

% GB_mex_burble (0) ;

GB_builtin_complex_set (true) ;

% C = A*D and C = D*A with GB_mex_AxB, which returns the result of GB_colscale
% and GB_rowscale without transplanting it into another matrix, and checks it
A = sprand (n, n, 0.05) ;
D = spdiags ((1:n)', 0, n, n) ;

C1 = A*D ;
C2 = GB_mex_AxB (A, D) ;
assert (norm (C1 - C2, 1) <= tol * norm (C1, 1)) ;

C1 = D*A ;
C2 = GB_mex_AxB (D, A) ;
assert (norm (C1 - C2, 1) <= tol * norm (C1, 1)) ;

% D has n entries in n vectors, but is not diagonal: D(:,n-1) has two entries
% and the last vector, D(:,n), is empty.  GB_is_diagonal must not read the row
% index of an entry in D(:,n), which is past the end of D->i.  The results are
% correct either way; the read is only found with valgrind or ASan, with 2 or
% more threads.
D (1,n-1) = 1 ;
D (n,n) = 0 ;
assert (nnz (D) == n) ;
C1 = A*D ;
C3 = D*A ;
for trial = 1:100
    C2 = GB_mex_AxB (A, D) ;
    assert (norm (C1 - C2, 1) <= tol * norm (C1, 1)) ;
    C2 = GB_mex_AxB (D, A) ;
    assert (norm (C3 - C2, 1) <= tol * norm (C3, 1)) ;
end

fprintf ('\ntest245: all tests passed\n') ;

