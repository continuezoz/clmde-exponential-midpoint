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
if isempty(sigma) || sigma(1) == 0
    Z = zeros(size(Zhat, 1), 0);
    rankKept = 0;
    defect = 0;
    return;
end

sMax = sigma(1);
s = sigma / sMax;
s4 = s.^4;
matrixNormScaled = sqrt(sum(s4));
tailScaled = sqrt(flipud(cumsum(flipud(s4))));

if absTol == 0
    tolScaled = relTol * matrixNormScaled;
else
    sMax2 = sMax^2;
    if sMax2 == 0
        tolScaled = inf;
    else
        tolScaled = max(absTol / sMax2, relTol * matrixNormScaled);
    end
end

rankKept = numel(sigma);
for r = 0:numel(sigma)
    if r == numel(sigma)
        currentTail = 0;
    else
        currentTail = tailScaled(r + 1);
    end
    if currentTail <= tolScaled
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
    defect = (sMax^2) * tailScaled(rankKept + 1);
end
end
