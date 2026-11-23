function s = format_num_or_dash(x, fmt)
%FORMAT_NUM_OR_DASH Format finite numbers and use -- otherwise.

if isfinite(x)
    s = sprintf(fmt, x);
else
    s = '--';
end
end
