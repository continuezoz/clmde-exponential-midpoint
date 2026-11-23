function Y = solve_lyap_rhs(B, rhs)
%SOLVE_LYAP_RHS Solve B'*Y + Y*B = rhs.

m = size(B, 1);
if exist('lyap', 'file') == 2
    Y = lyap(B', B, -rhs);
else
    K = kron(eye(m), B') + kron(B.', eye(m));
    Y = reshape(K \ rhs(:), m, m);
end
Y = symm(Y);
end
