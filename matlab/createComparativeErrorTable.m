% CHECK CHATGPT
function [dt, table2Summary] = createComparativeErrorTable(errorData, selection, dt)
%CREATECOMPARATIVEERRORTABLE Create the manuscript table from individual errors.
%
%   [dt, table2Summary] = createComparativeErrorTable(errorStruct, testMask, dt)
%       testMask is a logical vector selecting no-furniture observations from
%       every error3D vector. It must match the original vector lengths.
%       If errors are already filtered, pass [] and set
%       dt.errorsAlreadyFiltered = true explicitly.
%
%   [dt, table2Summary] = createComparativeErrorTable(matlabData, campaignIds, dt)
%       Backward-compatible cache form: derive the selection mask from the
%       saved referenceTest(:,4). Empty campaignIds defaults to
%       [1 8 15 22 29 51 86 94]. No model is retrained.
%
%   Input order:
%       Configurations: Monopoles-UC, Monopoles-SC, FSLWA-UC, FSLWA-SC.
%       Algorithms: SVR, Wk-NN, MLP, GPR.
%   Output order:
%       Configurations: FSLWA-SC, Monopoles-SC, FSLWA-UC, Monopoles-UC.
%       Algorithms: SVR, Wk-NN, MLP, GPR, Pooled.
%
%   Required dt field: outputPath (LaTeX filename).
%   Optional dt fields:
%       rowNames                 Five LaTeX algorithm labels in output order.
%       columnNames              Algorithm, Statistic, then four configurations.
%       valuesFormat             Four numeric formats; default %.2f.
%       tableLabel               Default: table:comparativeTable.
%       fontSize                 1..9; default 4 means LaTeX small.
%       highlightRevisions       Default true; mark newly calculated cells red.
%       retainManuscriptMeanSd   Default true; retain the 18 supplied mean/SD
%                                pairs and compute the two questioned pairs.
%                                false recomputes every displayed mean/SD.
%       errorsAlreadyFiltered    Default false; required for raw errors + [].
%
%   All medians and P90 values use the selected individual errors. Pooled
%   values use concatenated errors, never averaged algorithm quantiles.
%   Sample SD uses N-1. No missing observations are silently discarded.
%
%   dt.dataMatrix is 15-by-4 formatted text; dt.displayTable displays the
%   requested six-column table; dt.sampleCounts is 5-by-4. table2Summary has
%   20 rows, with reported means/SDs, computed means/SDs, source labels, and
%   mismatch flags at the manuscript's two-decimal precision. It is exported
%   beside the LaTeX file as a CSV with the same basename. Retained manuscript
%   entries are not automatically verified by generating this table.
%
%   LaTeX requires booktabs and, when highlighting is enabled, xcolor.
%   This function has its own local writer; no label-grouping helpers from
%   matlabTableToLatexTable are required.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    % CHECK CHATGPT
    % --- Descriptor defaults and input checks -------------------------------------------------------
    if nargin < 2
        selection = [];
    end
    if nargin < 3 || isempty(dt)
        dt = struct();
    end
    assert(isstruct(dt) && isscalar(dt), 'dt must be a scalar structure.');
    assert(isfield(dt,'outputPath'), 'Provide dt.outputPath for the LaTeX file.');
    if ~isfield(dt,'rowNames')
        dt.rowNames = ["SVR"; "W$k$-NN"; "MLP"; "GPR"; "Pooled"];
    end
    if ~isfield(dt,'columnNames')
        dt.columnNames = ["Algorithm", "Statistic", "FSLWA-SC", "Monopoles-SC", ...
            "FSLWA-UC", "Monopoles-UC"];
    end
    if ~isfield(dt,'valuesFormat'), dt.valuesFormat = repmat("%.2f",1,4); end
    if ~isfield(dt,'tableLabel'), dt.tableLabel = 'table:comparativeTable'; end
    if ~isfield(dt,'fontSize'), dt.fontSize = 4; end
    if ~isfield(dt,'highlightRevisions'), dt.highlightRevisions = true; end
    if ~isfield(dt,'retainManuscriptMeanSd'), dt.retainManuscriptMeanSd = true; end
    if ~isfield(dt,'errorsAlreadyFiltered'), dt.errorsAlreadyFiltered = false; end
    assert(numel(dt.rowNames)==5 && numel(dt.columnNames)==6 && numel(dt.valuesFormat)==4, ...
        'Table 2 requires five algorithm labels, six column labels, and four numeric formats.');
    validateattributes(dt.fontSize, {'numeric'}, {'scalar','integer','>=',1,'<=',9});
    optionNames = ["highlightRevisions","retainManuscriptMeanSd","errorsAlreadyFiltered"];
    for optionName = optionNames
        value = dt.(optionName);
        validateattributes(value, {'logical','numeric'}, {'scalar','real','finite','>=',0,'<=',1});
        assert(value==0 || value==1, '%s must be true or false.',char(optionName));
    end
    assert(isstruct(errorData) && isscalar(errorData), 'The error input must be a scalar structure.');

    % CHECK CHATGPT
    % --- Select no-furniture errors: cache metadata or an explicit logical mask -----------------------
    campaignIds = [];
    if isfield(errorData,'errorStruct') && isfield(errorData,'dataSets')
        errorStruct = errorData.errorStruct;
        assert(iscell(errorData.dataSets) && numel(errorData.dataSets)==4, ...
            'Use matlabData saved by MAIN Section 2.1.');
        campaignIds = selection;
        if isempty(campaignIds), campaignIds = [1 8 15 22 29 51 86 94]; end
        validateattributes(campaignIds, {'numeric'}, {'vector','real','finite','nonempty'});
        campaignIds = unique(campaignIds(:));
        reference = errorData.dataSets{1}.referenceTest;
        validateattributes(reference, {'numeric'}, {'2d','real','finite','nonempty'});
        assert(size(reference,2)==4, 'referenceTest must contain [x,y,z,campaignId].');
        for typeId = 2:4
            assert(isequaln(reference,errorData.dataSets{typeId}.referenceTest), ...
                'Test rows/campaigns must be aligned across the four configurations.');
        end
        assert(all(ismember(campaignIds,reference(:,4))), ...
            'At least one requested campaign is absent from the saved test data.');
        selectedRows = ismember(reference(:,4),campaignIds);
        nOriginalRows = size(reference,1);
    else
        errorStruct = errorData;
        assert(isfield(errorStruct,'type') && numel(errorStruct.type)==4, ...
            'errorStruct must contain the four antenna/channel configurations.');
        if isempty(selection)
            assert(dt.errorsAlreadyFiltered, ...
                ['For raw errorStruct with [], set dt.errorsAlreadyFiltered=true only when ' ...
                 'every vector already contains exclusively no-furniture test errors.']);
            nOriginalRows = numel(errorStruct.type(1).algorithm(1).error3D);
            selectedRows = true(nOriginalRows,1);
        else
            assert(islogical(selection) && isvector(selection), ...
                'For raw errorStruct, provide a logical no-furniture selection mask.');
            selectedRows = selection(:);
            nOriginalRows = numel(selectedRows);
        end
    end
    assert(any(selectedRows), 'No test observations match the requested selection.');

    % CHECK CHATGPT
    % --- Compute all statistics from individual errors ----------------------------------------------
    configurationOrder = [4 2 3 1];
    algorithmNames = ["SVR"; "Wk-NN"; "MLP"; "GPR"; "Pooled"];
    configurationNames = ["FSLWA-SC", "Monopoles-SC", "FSLWA-UC", "Monopoles-UC"];
    counts = zeros(5,4);
    means = nan(5,4);
    sds = nan(5,4);
    medians = nan(5,4);
    p90 = nan(5,4);

    for configurationIdx = 1:4
        typeId = configurationOrder(configurationIdx);
        algorithmErrors = cell(4,1);
        for algorithmIdx = 1:4
            values = errorStruct.type(typeId).algorithm(algorithmIdx).error3D;
            assert(isnumeric(values) && isreal(values) && isvector(values) && ...
                numel(values)==nOriginalRows, ...
                ['Configuration %d, algorithm %d: error3D must have one entry per original ' ...
                 'test row. A shortened vector cannot be aligned safely with campaign IDs.'], ...
                typeId,algorithmIdx);
            values = double(values(:));
            values = values(selectedRows);
            assert(all(isfinite(values) & values>=0), ...
                'Configuration %d, algorithm %d contains invalid selected errors.', ...
                typeId,algorithmIdx);
            algorithmErrors{algorithmIdx} = values;
        end
        % Pool the original observations before calculating ANY summary statistic.
        allErrors = [algorithmErrors; {vertcat(algorithmErrors{:})}];
        for algorithmIdx = 1:5
            values = allErrors{algorithmIdx};
            counts(algorithmIdx,configurationIdx) = numel(values);
            means(algorithmIdx,configurationIdx) = mean(values);
            sds(algorithmIdx,configurationIdx) = std(values,0);
            medians(algorithmIdx,configurationIdx) = median(values);
            p90(algorithmIdx,configurationIdx) = prctile(values,90);
        end
    end

    % CHECK CHATGPT
    % --- Retain the supplied manuscript entries, replacing only the two questioned mean/SD pairs -----
    % Rows: SVR, Wk-NN, MLP, GPR, Pooled. Columns follow the requested output order.
    manuscriptMeans = [ ...
        0.80  1.07  1.15  1.23; ...
         NaN  0.96  0.99  1.19; ...
        1.08  1.31  1.09  1.25; ...
        0.91  1.12  0.99  1.09; ...
         NaN  1.12  1.06  1.19];
    manuscriptSds = [ ...
        1.01  1.29  1.01  1.25; ...
         NaN  1.23  0.64  1.21; ...
        0.65  0.76  0.66  0.75; ...
        0.61  0.71  0.62  0.71; ...
         NaN  1.04  0.75  1.01];
    retained = dt.retainManuscriptMeanSd & isfinite(manuscriptMeans) & isfinite(manuscriptSds);
    reportedMeans = means;
    reportedSds = sds;
    reportedMeans(retained) = manuscriptMeans(retained);
    reportedSds(retained) = manuscriptSds(retained);
    source = repmat("Individual errors",5,4);
    source(retained) = "Submitted manuscript";
    matchesMean = reshape(compose('%.2f',reportedMeans(:)) == compose('%.2f',means(:)),5,4);
    matchesSd = reshape(compose('%.2f',reportedSds(:)) == compose('%.2f',sds(:)),5,4);
    mismatch = retained & ~(matchesMean & matchesSd);

    % CHECK CHATGPT
    % --- Save reported values and independently computed values side by side -------------------------
    Algorithm = repmat(algorithmNames,4,1);
    Configuration = repelem(configurationNames(:),5);
    table2Summary = table(Algorithm,Configuration,counts(:),reportedMeans(:),reportedSds(:), ...
        medians(:),p90(:),means(:),sds(:),source(:),mismatch(:), ...
        'VariableNames',{'Algorithm','Configuration','N','Mean_m','SD_m','Median_m','P90_m', ...
        'ComputedMean_m','ComputedSD_m','MeanSdSource','ManuscriptMismatch'});
    dt.recomputedMeanSd = ~retained;
    dt.manuscriptMismatch = mismatch;
    if any(mismatch(:))
        fprintf(['Table 2: %d retained manuscript mean/SD pairs differ from the saved errors ' ...
            'at two decimals. Inspect table2Summary.ManuscriptMismatch before submission.\n'], ...
            nnz(mismatch));
    end
    dt.sampleCounts = counts;
    dt.campaignIds = campaignIds.';
    dt.statisticNames = repmat(["Mean (SD)"; "Median"; "P90"],5,1);
    dt.dataMatrix = strings(15,4);
    for algorithmIdx = 1:5
        rows = (algorithmIdx-1)*3 + (1:3);
        for configurationIdx = 1:4
            fmt = char(dt.valuesFormat(configurationIdx));
            dt.dataMatrix(rows(1),configurationIdx) = sprintf([fmt,' (',fmt,')'], ...
                reportedMeans(algorithmIdx,configurationIdx),reportedSds(algorithmIdx,configurationIdx));
            dt.dataMatrix(rows(2),configurationIdx) = sprintf(fmt,medians(algorithmIdx,configurationIdx));
            dt.dataMatrix(rows(3),configurationIdx) = sprintf(fmt,p90(algorithmIdx,configurationIdx));
        end
    end
    dt.tableCaption = sprintf([ ...
        'Arithmetic mean (SD), median, and 90th percentile (P90) of positioning error, ' ...
        'in meters, by algorithm and configuration for test sessions without added furniture. ' ...
        'Sample counts are %d per algorithm--configuration cell and %d per pooled configuration.'], ...
        counts(1,1),counts(5,1));
    if dt.retainManuscriptMeanSd
        dt.tableNote = [ ...
            'Means and SDs are retained from the submitted manuscript except for the ' ...
            'W$k$-NN/FSLWA-SC entry and the pooled FSLWA-SC entry, which are recomputed from ' ...
            'the saved individual errors. Medians and P90 values are computed from the selected ' ...
            'no-furniture errors; pooled quantiles use concatenated errors, not averages of ' ...
            'algorithm-specific quantiles. Counts describe the selected error observations. ' ...
            'Retained manuscript entries must be checked against the computed values in the CSV.'];
    else
        dt.tableNote = [ ...
            'All statistics are computed from the selected no-furniture errors. Pooled ' ...
            'statistics use concatenated errors across the four algorithms. SD uses N-1. ' ...
            'Pooled counts are error observations, not independent physical positions.'];
    end
    algorithmLabels = strings(15,1);
    algorithmLabels(1:3:15) = algorithmNames;
    dt.displayTable = table(algorithmLabels,dt.statisticNames,dt.dataMatrix(:,1),dt.dataMatrix(:,2), ...
        dt.dataMatrix(:,3),dt.dataMatrix(:,4), 'VariableNames', ...
        {'Algorithm','Statistic','FSLWA_SC','Monopoles_SC','FSLWA_UC','Monopoles_UC'});

    [outputFolder,baseName] = fileparts(dt.outputPath);
    if ~isempty(outputFolder) && ~isfolder(outputFolder), mkdir(outputFolder); end
    localWriteComparativeErrorTable(dt);
    dt.csvOutputPath = fullfile(outputFolder,strcat(baseName,'.csv'));
    writetable(table2Summary,dt.csvOutputPath);
end

% CHECK CHATGPT
function localWriteComparativeErrorTable(dt)
%LOCALWRITECOMPARATIVEERRORTABLE Write three statistic rows for each algorithm.
%
%   Row/column labels and the table note are LaTeX text. Numeric cells are
%   already formatted. When enabled, revision highlighting marks the caption,
%   statistic additions, all recomputed numeric cells, and the explanatory note.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    [fid,message] = fopen(dt.outputPath,'w','n','UTF-8');
    assert(fid>=0,'Could not create the LaTeX table: %s',message);
    closeFile = onCleanup(@() fclose(fid)); %#ok<NASGU>
    fonts = ["tiny","scriptsize","footnotesize","small","normalsize", ...
        "large","Large","huge","Huge"];
    if dt.highlightRevisions
        mark = @(value) "\textcolor{red}{" + string(value) + "}";
    else
        mark = @(value) string(value);
    end
    fprintf(fid,'%s\n','\begin{table}[tbp]','\centering');
    fprintf(fid,'%s\n',char("\caption{" + mark(dt.tableCaption) + "}"));
    fprintf(fid,'%s\n',char("\label{" + string(dt.tableLabel) + "}"));
    fprintf(fid,'%s\n',char("\" + fonts(dt.fontSize)));
    fprintf(fid,'%s\n','\setlength{\tabcolsep}{4pt}','\renewcommand{\arraystretch}{1.06}');
    fprintf(fid,'%s\n','\begin{tabular}{@{}llcccc@{}}','\toprule');
    headers = string(dt.columnNames(:).');
    headers(2) = mark(headers(2));
    fprintf(fid,'%s\n',[char(strjoin(headers,' & ')), ' \\']);
    fprintf(fid,'%s\n','\midrule');
    for algorithmIdx = 1:5
        if algorithmIdx==5
            fprintf(fid,'%s\n','\midrule');
        elseif algorithmIdx>1
            fprintf(fid,'%s\n','\addlinespace');
        end
        for statisticIdx = 1:3
            rowIdx = (algorithmIdx-1)*3 + statisticIdx;
            algorithmLabel = "";
            if statisticIdx==1, algorithmLabel = string(dt.rowNames(algorithmIdx)); end
            statisticLabel = dt.statisticNames(rowIdx);
            if statisticIdx>1, statisticLabel = mark(statisticLabel); end
            numericCells = dt.dataMatrix(rowIdx,:);
            if statisticIdx==1
                columns = dt.recomputedMeanSd(algorithmIdx,:);
                numericCells(columns) = mark(numericCells(columns));
            else
                numericCells = mark(numericCells);
            end
            cells = [algorithmLabel,statisticLabel,numericCells];
            fprintf(fid,'%s\n',[char(strjoin(cells,' & ')), ' \\']);
        end
    end
    fprintf(fid,'%s\n','\bottomrule','\end{tabular}','\par\smallskip');
    fprintf(fid,'%s\n','\begin{minipage}{0.98\linewidth}\footnotesize');
    fprintf(fid,'%s\n',char(mark(dt.tableNote)));
    fprintf(fid,'%s\n','\end{minipage}','\end{table}');
end
