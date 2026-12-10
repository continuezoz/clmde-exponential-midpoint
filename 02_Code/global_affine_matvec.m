function y = global_affine_matvec(x, prob)
%GLOBAL_AFFINE_MATVEC Apply the augmented coupled Lyapunov operator.

m = prob.m;
N = prob.N;
mm = m * m;
z = x(1:N * mm);
alpha = x(end);
y = zeros(size(x), 'like', x);

P = cell(N, 1);
for i = 1:N
    idx = (i - 1) * mm + (1:mm);
    P{i} = reshape(z(idx), m, m);
end

for i = 1:N
    Yi = prob.A{i}' * P{i} + P{i} * prob.A{i} + alpha * prob.Q{i};
    for j = 1:N
        if prob.Pi(i, j) ~= 0
            Yi = Yi + prob.Pi(i, j) * P{j};
        end
    end
    idx = (i - 1) * mm + (1:mm);
    y(idx) = Yi(:);
end

% The final coordinate represents the constant affine component.
y(end) = 0;
end
