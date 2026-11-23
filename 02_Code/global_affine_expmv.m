function Y = global_affine_expmv(flag, X, prob)
%GLOBAL_AFFINE_EXPMV Apply the augmented operator in the EXPMV interface.

switch flag
    case 'real'
        Y = isreal(prob.Pi) && all(cellfun(@isreal, prob.A)) && ...
            all(cellfun(@isreal, prob.Q));
    case 'notransp'
        Y = zeros(size(X), 'like', X);
        for k = 1:size(X, 2)
            Y(:, k) = global_affine_matvec(X(:, k), prob);
        end
    case 'transp'
        Y = apply_adjoint(X, prob);
    otherwise
        error('global_affine_expmv:UnknownFlag', ...
            'Unsupported EXPMV flag: %s.', flag);
end
end

function Y = apply_adjoint(X, prob)
m = prob.m;
N = prob.N;
mm = m^2;
Y = zeros(size(X), 'like', X);

for k = 1:size(X, 2)
    P = cell(N, 1);
    for i = 1:N
        idx = (i - 1) * mm + (1:mm);
        P{i} = reshape(X(idx, k), m, m);
    end

    for j = 1:N
        Yj = prob.A{j} * P{j} + P{j} * prob.A{j}';
        for i = 1:N
            Yj = Yj + conj(prob.Pi(i, j)) * P{i};
        end
        idx = (j - 1) * mm + (1:mm);
        Y(idx, k) = Yj(:);
    end

    affineEntry = 0;
    for i = 1:N
        idx = (i - 1) * mm + (1:mm);
        affineEntry = affineEntry + prob.Q{i}(:)' * X(idx, k);
    end
    Y(end, k) = affineEntry;
end
end
