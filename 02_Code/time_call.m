function t = time_call(fun)
%TIME_CALL Warm up once, then return the minimum of three wall-clock runs.

repeats = 3;
vals = zeros(repeats, 1);
fun();
for r = 1:repeats
    tic;
    fun();
    vals(r) = toc;
end
t = min(vals);
end
