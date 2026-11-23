function P = factors_to_cells(Z)
%FACTORS_TO_CELLS Convert low-rank factors to full PSD matrices.

P = cell(numel(Z), 1);
for i = 1:numel(Z)
    P{i} = symm(Z{i} * Z{i}');
end
end
