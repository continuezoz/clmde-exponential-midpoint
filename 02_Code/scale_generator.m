function PiScaled = scale_generator(Pi, alpha)
%SCALE_GENERATOR Scale off-diagonal Markov transition rates.

PiScaled = alpha * Pi;
PiScaled(1:size(PiScaled, 1) + 1:end) = 0;
for i = 1:size(PiScaled, 1)
    PiScaled(i, i) = -sum(PiScaled(i, :));
end
end
