function heatmaps = plotRSSHeatmapsGrid(plotName,RSS, coords, gridStep, interpMethod)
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
% Output:
%   heatmaps     : structure containing the generated grids

    if nargin < 4
        interpMethod = 'natural';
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
        % Plot heatmap
        % -------------------------------
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
       ax = axes(fig);
       plotUtils = getPlotUtils()
       rssLimits = [-70 -30];

        imagesc(ax, xCenters, yCenters, Zfinal);
        set(ax, 'YDir', 'normal');
        
        axis(ax, 'equal', 'tight');
        colormap(ax, turbo);
        clim(ax, rssLimits);   % For older MATLAB versions, use caxis(ax,rssLimits)

        % Axes formatting
        set(ax, ...
            'FontName', 'Times New Roman', ...
            'FontSize', plotUtils.tickSize, ...
            'LineWidth', 0.75);
        
        xlabel(ax, 'x (m)', ...
            'FontSize', plotUtils.labelSize, ...
            'FontName', 'Times New Roman', ...
            'Interpreter', 'none');
        
        ylabel(ax, 'y (m)', ...
            'FontSize', plotUtils.labelSize, ...
            'FontName', 'Times New Roman', ...
            'Interpreter', 'none');
        
        title(ax, sprintf('RSS Heatmap - Transmitter %d', tx), ...
            'FontSize', plotUtils.titleSize, ...
            'FontName', 'Times New Roman', ...
            'Interpreter', 'none');
        
        % Colorbar formatting
        cb = colorbar(ax);
        cb.FontName = 'Times New Roman';
        cb.FontSize = plotUtils.tickSize;
        cb.Label.String = 'RSS (dBm)';
        cb.Label.FontName = 'Times New Roman';
        cb.Label.FontSize = plotUtils.labelSize;
        cb.Label.Interpreter = 'none';
        
        hold(ax, 'on');
        scatter(ax, x(valid), y(valid), 25, rssValid, ...
            'filled', ...
            'MarkerEdgeColor', 'k');
        hold(ax, 'off');
        
        % Re-apply common color limits after scatter
        clim(ax, rssLimits);

        print(fig,strcat("results/Heatmaps/",strcat(plotName,"_","Antenna_",num2str(tx)),'.pdf'),'-dpdf');

    end
end