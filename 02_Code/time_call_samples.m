function [timing, representative] = time_call_samples(fun, repeats)
%TIME_CALL_SAMPLES Warm up once and retain every measured runtime.
if nargin < 2
    repeats = 3;
end
validateattributes(repeats, {'numeric'}, {'scalar','integer','>=',1});
warmup = fun(); %#ok<NASGU>
clear warmup;
samples = zeros(repeats,1);
outputs = cell(repeats,1);
for r = 1:repeats
    timerId = tic;
    outputs{r} = fun();
    samples(r) = toc(timerId);
end
med = median(samples);
[~, idx] = min(abs(samples - med));
representative = outputs{idx};
timing = struct('samples', samples, 'median', med, 'minimum', min(samples), ...
    'maximum', max(samples), 'repeats', repeats);
end
