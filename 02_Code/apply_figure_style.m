function apply_figure_style(fig, layout)
%APPLY_FIGURE_STYLE Use consistent axes boxes and panel aspect ratios.

if nargin < 2
    layout = 'single';
end

set(fig, 'Color', 'w', 'Units', 'inches');
switch layout
    case 'single-wide'
        set(fig, 'Position', [1, 1, 5.8, 3.6]);
        makeSquare = false;
    case 'two-square'
        set(fig, 'Position', [1, 1, 5.8, 2.75]);
        makeSquare = true;
    case 'two-square-legend'
        set(fig, 'Position', [1, 1, 5.8, 3.15]);
        makeSquare = true;
    case 'four-square'
        set(fig, 'Position', [1, 1, 5.8, 6.0]);
        makeSquare = true;
    case 'three-panel'
        set(fig, 'Position', [1, 1, 7.2, 3.0]);
        makeSquare = true;
    otherwise
        set(fig, 'Position', [1, 1, 4.8, 3.6]);
        makeSquare = true;
end

axesList = findall(fig, 'Type', 'axes');
for k = 1:numel(axesList)
    ax = axesList(k);
    set(ax, ...
        'Box', 'on', ...
        'LineWidth', 0.8, ...
        'FontSize', 8.5, ...
        'TitleFontWeight', 'normal', ...
        'TitleFontSizeMultiplier', 1.0, ...
        'LabelFontSizeMultiplier', 1.05, ...
        'TickDir', 'out', ...
        'Layer', 'top');
    if makeSquare
        pbaspect(ax, [1, 1, 1]);
    end
end
end
