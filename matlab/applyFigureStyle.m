function applyFigureStyle(ax, style, lgd, cb)
%APPLYFIGURESTYLE Apply the common fonts, line widths and marker size to an axes.
%
%   applyFigureStyle(ax, style) formats the axes, its X/Y labels and title, the markers of its lines
%   and sets ax.Position to style.axesPosition.
%   applyFigureStyle(ax, style, lgd) also formats the legend lgd (use [] to skip it).
%   applyFigureStyle(ax, style, lgd, cb) also formats the colorbar cb and, if style has the field
%   colorbarPosition, positions it.
%
%   Call it after xlabel, ylabel, title, legend and colorbar have been created. The style comes from
%   getFigureStyle. For figures whose axes use another layout (heatmaps), pass a copy of the style
%   in which axesPosition has been replaced.

    set(ax,'LineWidth',style.axesLineWidth);
    set(ax,'FontName',style.fontName,'FontSize',style.tickFontSize);
    set(get(ax,'XLabel'),'FontName',style.fontName,'FontSize',style.labelFontSize);
    set(get(ax,'YLabel'),'FontName',style.fontName,'FontSize',style.labelFontSize);
    set(get(ax,'Title'),'FontName',style.fontName,'FontSize',style.titleFontSize);

    if nargin > 2 && ~isempty(lgd)
        set(lgd,'FontName',style.fontName,'FontSize',style.legendFontSize);
    end

    % Marker size of every line that has markers (lines without markers are not modified).
    dataLines = findobj(ax,'Type','Line');
    for lineIdx = 1:numel(dataLines)
        if ~strcmp(dataLines(lineIdx).Marker,'none')
            dataLines(lineIdx).MarkerSize = style.markerSize;
        end
    end

    ax.Position = style.axesPosition;

    if nargin > 3 && ~isempty(cb)
        cb.FontName         = style.fontName;
        cb.FontSize         = style.tickFontSize;
        cb.LineWidth        = style.axesLineWidth;
        cb.Label.FontName   = style.fontName;
        cb.Label.FontSize   = style.labelFontSize;
        if isfield(style,'colorbarPosition')
            cb.Position = style.colorbarPosition;
        end
    end
end
