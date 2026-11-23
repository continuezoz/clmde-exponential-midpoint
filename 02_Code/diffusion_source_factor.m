function source = diffusion_source_factor(prob, Z, i)
%DIFFUSION_SOURCE_FACTOR Positive factor of forcing plus mode coupling.

source = prob.G{i};
for j = 1:prob.N
    if j ~= i && prob.Pi(i, j) > 0
        source = [source, sqrt(prob.Pi(i, j)) * Z{j}]; %#ok<AGROW>
    end
end
end
