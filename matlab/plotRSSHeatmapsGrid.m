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
%                  MAIN.m, created by getFigureStyle). Fields that are not provided, or the whole
%                  argument, take the default values of getFigureStyle, the same function that
%                  defines the style of the figures of MAIN.m. The layout of the axes and the
%                  colorbar can be changed with the fields heatmapAxesPosition and
%                  colorbarPosition. The figure is created, formatted and saved with
%                  createStyledFigure, applyFigureStyle and exportStyledFigure.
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
    if nargin < 7 || ~isstruct(figureStyle)
        figureStyle = struct();
    end
    style = getFigureStyle(figureStyle);

    % Same style, with the axes layout of the heatmaps
    heatmapStyle = style;
    heatmapStyle.axesPosition = style.heatmapAxesPosition;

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

        fig = createStyledFigure(style);

        ax = axes(fig);

        imagesc(ax, xCenters, yCenters, Zfinal);
        set(ax, 'YDir', 'normal');

        % Do not use axis equal if you want a wider figure
        axis(ax, 'tight');

        % Make the heatmap box slightly wider than high
        pbaspect(ax, [1.25 1 1]);

        colormap(ax, turbo);
        clim(ax, rssLimits);     % Use caxis(ax,rssLimits) for older MATLAB versions

        % Axes labels (fonts and line widths are set by applyFigureStyle)
        set(ax, 'Box', 'on');
        xlabel(ax, 'x (m)', 'Interpreter', 'none');
        ylabel(ax, 'y (m)', 'Interpreter', 'none');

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

        title(ax, titleText, 'Interpreter', 'none');

        % Colorbar
        cb                   = colorbar(ax);
        cb.Label.String      = 'RSS (dBm)';
        cb.Label.Interpreter = 'none';

        % Common style: fonts, line widths, and layout of the heatmap and the colorbar
        applyFigureStyle(ax, heatmapStyle, [], cb);

        % Re-apply common color limits
        clim(ax, rssLimits);

        % Output folder
        outputFolder = fullfile('results', 'Heatmaps');
        if ~exist(outputFolder, 'dir')
            mkdir(outputFolder);
        end

        titleText = strrep(titleText," ","_");
        titleText = strrep(titleText,"-","_");

        % Figures associated with first transmitter in each case are for articles
        % figure is addedd to the name.
        if (tx < 4)

           if(strcmp(label,"Monopole"))
               baseName = sprintf('figure7_%s', titleText);
           else
               baseName = sprintf('figure6_%s', titleText);
           end

        else
            baseName = sprintf('%s', titleText);
        end

        % Saves baseName.pdf and baseName.fig and closes the figure
        exportStyledFigure(fig, fullfile(outputFolder, baseName));
    end
end
