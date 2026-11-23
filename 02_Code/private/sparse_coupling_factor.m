function source = sparse_coupling_factor(prob, Z, i, coupTol)
%SPARSE_COUPLING_FACTOR Concatenate active off-diagonal coupling factors.

parts = cell(1, prob.N);
count = 0;
for j = 1:prob.N
    if j ~= i && prob.Pi(i, j) > 0 && ~isempty(Z{j})
        count = count + 1;
        parts{count} = sqrt(prob.Pi(i, j)) * Z{j};
    end
end
if count == 0
    source = zeros(prob.m, 0);
else
    source = [parts{1:count}];
    if nargin >= 4 && size(source, 2) > 1 && coupTol > 0
        source = compress_factor(source, 0, coupTol);
    end
end
end
