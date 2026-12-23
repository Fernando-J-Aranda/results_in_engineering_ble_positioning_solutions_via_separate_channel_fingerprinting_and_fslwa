function style = getFigureStyle(overrides)
%GETFIGURESTYLE Common style of every figure of the article.
%
%   style = getFigureStyle() returns the default style structure.
%   style = getFigureStyle(overrides) returns the default style in which the fields of the structure
%   overrides replace the default values (fields that are not provided keep the default).
%
%   This is the only place where the default sizes, fonts, line widths and marker size are defined.
%   MAIN.m and plotRSSHeatmapsGrid obtain their style from here, create their figures with
%   createStyledFigure, format them with applyFigureStyle and save them with exportStyledFigure.
%
%   Fields:
%     widthCm, heightCm     Figure size (cm); also the PDF page size.
%     axesPosition          Normalized axes position of the line plots (room for the legend).
%     fontName              Font of every text.
%     axesLineWidth         Axes box, ticks and colorbar.
%     tickFontSize          Tick labels.
%     legendFontSize        Legend.
%     labelFontSize         X and Y labels and colorbar label.
%     titleFontSize         Title.
%     dataLineWidth         Curves.
%     markerSize            Markers of every line that has markers (set by updateOptions.markerSize).
%     visibility            "on" or "off".
%     heatmapAxesPosition   Normalized axes position of the RSS heatmaps.
%     colorbarPosition      Normalized colorbar position of the RSS heatmaps.

    style = struct();
    style.widthCm             = 40;
    style.heightCm            = 30;
    style.axesPosition        = [0.15 0.17 0.80 0.62];
    style.fontName            = 'Times New Roman';
    style.axesLineWidth       = 4;
    style.tickFontSize        = 30;
    style.legendFontSize      = 35;
    style.labelFontSize       = 33;
    style.titleFontSize       = 35;
    style.dataLineWidth       = 6;
    style.markerSize          = 12;
    style.visibility          = "off";
    style.heatmapAxesPosition = [0.12 0.15 0.68 0.72];
    style.colorbarPosition    = [0.83 0.15 0.03 0.72];

    if nargin > 0 && isstruct(overrides)
        overrideFields = fieldnames(overrides);
        for fieldIdx = 1:numel(overrideFields)
            style.(overrideFields{fieldIdx}) = overrides.(overrideFields{fieldIdx});
        end
    end
end
