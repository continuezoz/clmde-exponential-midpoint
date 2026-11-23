function [nodes, weights] = positive_gauss_quadrature(h, order)
%POSITIVE_GAUSS_QUADRATURE Positive Gauss-Legendre rule on [0,h].

switch order
    case 1
        nodes = h / 2;
        weights = h;
    case 2
        nodes = h * [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6];
        weights = h * [0.5, 0.5];
    case 3
        nodes = h * [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10];
        weights = h * [5 / 18, 4 / 9, 5 / 18];
    otherwise
        error('positive_gauss_quadrature:Order', ...
            'Quadrature order must be 1, 2, or 3.');
end
end
