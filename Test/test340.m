function test340
%TEST340 eWiseMult with a hypersparse mask held by row, and C held by column

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

% C<M> += A.*B, where C is hypersparse and held by column, M is hypersparse and
% held by row, A is sparse with all entries present, and B is bitmap.
% GB_ewise transposes M into MT, and T = A.*B is computed with T->h a shallow
% copy of MT->h.  In v10.5.3 and earlier, GB_ewise moved MT->h into T, but
% GB_accum_mask frees T before it uses MT as the mask: a use-after-free.
% Only a build with -fsanitize=address detects it reliably.

fprintf ('test340 --------------- eWiseMult with a transposed mask\n') ;

rng ('default') ;

for n = [8 14 20 50]
    for trial = 1:4
        for structural = 0:1

            clear C M A B
            C.matrix = sparse (n, n) ;
            C.matrix (2, n) = 1 ;
            C.sparsity = 1 ;        % hypersparse
            C.is_csc = true ;
            M.matrix = spones (sprand (n, n, 0.5)) ;
            M.sparsity = 1 ;        % hypersparse
            M.is_csc = false ;
            A.matrix = sparse (2 * ones (n)) ;
            A.sparsity = 2 ;        % sparse, with all entries present
            A.is_csc = false ;
            B.matrix = sprand (n, n, 0.5) ;
            B.sparsity = 4 ;        % bitmap
            B.is_csc = true ;
            if (structural)
                desc = struct ('mask', 'structural') ;
            else
                desc = [ ] ;
            end

            % C<M> += A.*B
            C1 = GB_spec_Matrix_eWiseMult (C, M, 'plus', 'times', A, B, desc) ;
            C2 = GB_mex_Matrix_eWiseMult  (C, M, 'plus', 'times', A, B, desc) ;
            GB_spec_compare (C1, C2) ;

        end
    end
end

fprintf ('test340: all tests passed\n') ;
