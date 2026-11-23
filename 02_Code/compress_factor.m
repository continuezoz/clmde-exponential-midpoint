function [Z, rankKept, defect] = compress_factor(Zhat, absTol, relTol)
%COMPRESS_FACTOR Truncate a PSD factor by the induced matrix defect.

if nargin < 2 || isempty(absTol)
    absTol = 0;
end
if nargin < 3 || isempty(relTol)
    relTol = 0;
end
if isempty(Zhat)
    Z = Zhat;
    rankKept = 0;
    defect = 0;
    return;
end

[Q, R] = qr(Zhat, 0);
[U, S, ~] = svd(R, 'econ');
sigma = diag(S);
matrixNorm = sqrt(sum(sigma.^4));
tol = max(absTol, relTol * matrixNorm);

tail = sqrt(flipud(cumsum(flipud(sigma.^4))));
rankKept = numel(sigma);
for r = 0:numel(sigma)
    if r == numel(sigma)
        currentTail = 0;
    else
        currentTail = tail(r + 1);
    end
    if currentTail <= tol
        rankKept = r;
        break;
    end
end

if rankKept == 0
    Z = zeros(size(Zhat, 1), 0);
else
    Z = Q * U(:, 1:rankKept) * S(1:rankKept, 1:rankKept);
end
if rankKept == numel(sigma)
    defect = 0;
else
    defect = tail(rankKept + 1);
end
end
