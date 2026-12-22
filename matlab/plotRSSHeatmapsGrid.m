function heatmaps = plotRSSHeatmapsGrid(~,RSS, coords, gridStep, interpMethod,label,figureStyle)
% plotRSSHeatmapsGrid
%
% Creates one RSS heatmap per transmitter.
%
% Inputs:
%   RSS          : N x T matrix
%                  N = number of fingerprinting points
%                  T = number of transmitters
%
%   coords       : N x 2 matrix with coordinates [x, y]
%
%   gridStep     : grid cell size, for example 0.5, 1, 2, etc.
%
%   interpMethod : optional interpolation method:
%                  'natural', 'linear', or 'nearest'
%                  Default: 'natural'
%
%   label        : antenna label used in the title ("FSLWA" or, for example, "Monopole")
%
%   figureStyle  : optional structure with the common figure style (the figureStyle structure of
%                  MAIN.m: widthCm, heightCm, fontName, axesLineWidth, tickFontSize, labelFontSize,
%                  titleFontSize and visibility). Fields that are not provided, or the whole
%                  argument, take the values of localDefaultFigureStyle, which are the same as in
%                  MAIN.m. The layout of the axes and the colorbar can be changed with the fields
%                  heatmapAxesPosition and colorbarPosition.
%
% Output:
%   heatmaps     : structure containing the generated grids

    if nargin < 5 || isempty(interpMethod)
        interpMethod = 'natural';
    end

    if nargin < 6 || isempty(label)
        label = "";
    end

    % Common figure style (shared with the rest of the figures of the article)
    style = localDefaultFigureStyle();
    if nargin >= 7 && isstruct(figureStyle)
        styleFields = fieldnames(figureStyle);
        for fieldIdx = 1:numel(styleFields)
            style.(styleFields{fieldIdx}) = figureStyle.(styleFields{fieldIdx});
        end
    end

    % -------------------------------
    % Input validation
    % -------------------------------
    if size(RSS, 1) ~= size(coords, 1)
        error('RSS and coords must have the same number of rows.');
    end

    if size(coords, 2) ~= 2
        error('coords must be an N x 2 matrix: [x, y].');
    end

    if ~isscalar(gridStep) || gridStep <= 0
        error('gridStep must be a positive scalar.');
    end

    x = coords(:, 1);
    y = coords(:, 2);

    numTx = size(RSS, 2);

    % -------------------------------
    % Define grid edges and centers
    % -------------------------------
    xMin = floor(min(x) / gridStep) * gridStep;
    xMax = ceil(max(x) / gridStep) * gridStep;

    yMin = floor(min(y) / gridStep) * gridStep;
    yMax = ceil(max(y) / gridStep) * gridStep;

    if xMin == xMax
        xMax = xMin + gridStep;
    end

    if yMin == yMax
        yMax = yMin + gridStep;
    end

    xEdges = xMin:gridStep:xMax;
    yEdges = yMin:gridStep:yMax;

    xCenters = xEdges(1:end-1) + gridStep / 2;
    yCenters = yEdges(1:end-1) + gridStep / 2;

    [Xgrid, Ygrid] = meshgrid(xCenters, yCenters);

    nx = numel(xCenters);
    ny = numel(yCenters);

    % Store output
    heatmaps.X = Xgrid;
    heatmaps.Y = Ygrid;
    heatmaps.Z = cell(numTx, 1);
    heatmaps.xCenters = xCenters;
    heatmaps.yCenters = yCenters;

    % -------------------------------
    % Assign real points to grid cells
    % -------------------------------
    xBinAll = discretize(x, xEdges);
    yBinAll = discretize(y, yEdges);

    channelLabels = ["Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39"];
    group = [1 1 1 2 2 2 3 3 3 4 4 4];

    for tx = 1:numTx

        rssTx = RSS(:, tx);

        valid = ~isnan(x) & ~isnan(y) & ~isnan(rssTx) & ...
                ~isnan(xBinAll) & ~isnan(yBinAll);

        xBin = xBinAll(valid);
        yBin = yBinAll(valid);
        rssValid = rssTx(valid);

        % Grid initialized with NaN
        Zmeasured = NaN(ny, nx);

        % Convert 2D grid indices to linear indices
        linearIdx = sub2ind([ny, nx], yBin, xBin);

        % If multiple measured points fall in the same grid cell,
        % use their average RSS value.
        cellValues = accumarray( ...
            linearIdx, ...
            rssValid, ...
            [ny * nx, 1], ...
            @mean, ...
            NaN);

        Zmeasured(:) = cellValues;

        % -------------------------------
        % Interpolate missing grid cells
        % -------------------------------
        Zfinal = Zmeasured;

        measuredMask = ~isnan(Zmeasured);
        missingMask = isnan(Zmeasured);

        if nnz(measuredMask) == 0
            warning('Transmitter %d has no valid RSS values. Skipping.', tx);
            continue;
        elseif nnz(measuredMask) == 1
            % If only one valid point exists, fill everything with that value
            Zfinal(missingMask) = Zmeasured(measuredMask);
        else
            % Interpolate only the empty cells
            try
                F = scatteredInterpolant( ...
                    Xgrid(measuredMask), ...
                    Ygrid(measuredMask), ...
                    Zmeasured(measuredMask), ...
                    interpMethod, ...
                    'nearest');

                Zinterp = F(Xgrid, Ygrid);

                % Keep real measured grid-cell values unchanged
                Zfinal(missingMask) = Zinterp(missingMask);

            catch
                % Fallback to nearest-neighbor filling
                warning('Interpolation failed for transmitter %d. Using nearest neighbor.', tx);

                Zfinal = nearestFill(Xgrid, Ygrid, Zmeasured);
            end
        end

        heatmaps.Z{tx} = Zfinal;

        % -------------------------------
        % Plot heatmap (same fonts and line widths as the rest of the figures)
        % -------------------------------
        rssLimits = [-70 -30];

        fig = figure( ...
            'Units','centimeters', ...
            'Position',[2 2 style.widthCm style.heightCm], ...
            'PaperUnits','centimeters', ...
            'PaperSize',[style.widthCm style.heightCm], ...
            'PaperPosition',[0 0 style.widthCm style.heightCm], ...
            'Color','w', ...
            'Visible',style.visibility);

        ax = axes(fig);

        imagesc(ax, xCenters, yCenters, Zfinal);
        set(ax, 'YDir', 'normal');

        % Do not use axis equal if you want a wider figure
        axis(ax, 'tight');

        % Make the heatmap box slightly wider than high
        pbaspect(ax, [1.25 1 1]);

        colormap(ax, turbo);
        clim(ax, rssLimits);     % Use caxis(ax,rssLimits) for older MATLAB versions

        % Axes formatting
        set(ax, 'FontName', style.fontName, 'FontSize', style.tickFontSize, ...
            'LineWidth', style.axesLineWidth, 'Box', 'on');
        xlabel(ax, 'x (m)', 'FontName', style.fontName, 'FontSize', style.labelFontSize, 'Interpreter', 'none');
        ylabel(ax, 'y (m)', 'FontName', style.fontName, 'FontSize', style.labelFontSize, 'Interpreter', 'none');

        if (contains(label,"FSLWA"))

            txValue = string(group(tx));
            if (group(tx)<3)
                labelChar = char(strcat(label,"1"));
            else
                labelChar = char(strcat(label,"2"));
            end
            titleText = sprintf('Port %s - %s - %s', txValue, labelChar, channelLabels(tx(1)));

        else
            labelChar = char(string(label));
            txValue = string(group(tx));
            titleText = sprintf('%s %s - %s', labelChar, txValue, channelLabels(tx(1)));
        end

        title(ax, titleText, 'FontName', style.fontName, 'FontSize', style.titleFontSize, 'Interpreter', 'none');

        % Colorbar formatting
        cb                   = colorbar(ax);
        cb.FontName          = style.fontName;
        cb.FontSize          = style.tickFontSize;
        cb.LineWidth         = style.axesLineWidth;
        cb.Label.String      = 'RSS (dBm)';
        cb.Label.FontName    = style.fontName;
        cb.Label.FontSize    = style.labelFontSize;
        cb.Label.Interpreter = 'none';

        % Layout of the heatmap and the colorbar
        ax.Position = style.heatmapAxesPosition;
        cb.Position = style.colorbarPosition;

        % Re-apply common color limits
        clim(ax, rssLimits);

        % Output folder
        outputFolder = fullfile('results', 'Heatmaps');
        if ~exist(outputFolder, 'dir')
            mkdir(outputFolder);
        end

        titleText = strrep(titleText," ","_");
        titleText = strrep(titleText,"-","_");
        outputFile = fullfile( ...
            outputFolder, ...
            sprintf('%s.pdf', titleText));

        outputFile2 = fullfile( ...
            outputFolder, ...
            sprintf('%s.fig', titleText));

        exportgraphics(fig, outputFile, ...
            'ContentType', 'vector', ...
            'BackgroundColor', 'white');
        savefig(fig,outputFile2);

        close(fig);
    end
end

function style = localDefaultFigureStyle()
%LOCALDEFAULTFIGURESTYLE Figure style used when no style is passed to plotRSSHeatmapsGrid.
%
%   The values are the same as in the figureStyle structure of MAIN.m, so that the heatmaps have
%   the same size, fonts and line widths as the rest of the figures. The last two fields define the
%   layout (normalized units) of the heatmap and its colorbar, which MAIN.m does not set.

    style = struct();
    style.widthCm       = 40;                % Figure width (cm); also PDF page width.
    style.heightCm      = 30;                % Figure height (cm); also PDF page height.
    style.fontName      = 'Times New Roman';
    style.axesLineWidth = 4;                 % Axes box, ticks and colorbar.
    style.tickFontSize  = 24;                % Tick labels.
    style.labelFontSize = 30;                % X and Y labels, colorbar label.
    style.titleFontSize = 30;
    style.visibility    = "off";

    style.heatmapAxesPosition = [0.12 0.15 0.68 0.72];
    style.colorbarPosition    = [0.83 0.15 0.03 0.72];
end