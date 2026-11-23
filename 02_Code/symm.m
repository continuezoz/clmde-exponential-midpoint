function S = symm(A)
%SYMM Symmetric part used to remove roundoff-level skew components.
S = 0.5 * (A + A');
end
