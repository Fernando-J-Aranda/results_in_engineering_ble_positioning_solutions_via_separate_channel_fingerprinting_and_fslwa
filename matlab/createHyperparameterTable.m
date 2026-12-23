function hyperparameterTable = createHyperparameterTable(matlabData, options)
%CREATEHYPERPARAMETERTABLE Selected hyperparameters of the trained models (Table 2 of the article).
%
% Syntax:
%   hyperparameterTable = createHyperparameterTable(matlabData)
%   hyperparameterTable = createHyperparameterTable(matlabData, options)
%
% Description:
%   Reads the hyperparameters selected for every algorithm and configuration and returns them as a
%   table of strings: one row per hyperparameter (and per x and y regressor for SVR, MLP and GPR) and
%   one column per configuration. Nothing is retrained.
%     - Wk-NN: read from the one-row table returned by the optimizer (k, metricId and WeightFunc). The
%       distance metric and the weighting function are also given by name.
%     - SVR, MLP and GPR: read from the final fitted x and y regressors. Each optimizer returns a model
%       handle that captures the regressors as bestX, bestY and bestZ, so they are read from the
%       workspace of that handle. This includes the values that the optimizers do not return in their
%       parameter tables: the SVR box constraint C, the MLP hidden layer sizes and L2 penalty lambda, and
%       the GPR noise SD sigma_n.
%   The search spaces written in the LaTeX table depend on the training conditions. The optimizers use the
%   option completeSearch (false = reduced search, true = full search), which MAIN.m stores in
%   matlabData.optimizationOptions. By default the table describes only the search that was used: the
%   reduced ranges or the full ranges, never both (see options.searchMode).
%   When options.outputFolder is set, the function also writes
%     table2_selectedHyperparameters.csv   the table that is returned,
%     table2_hyperparameters.tex           the LaTeX table of the article (same layout as the paper).
%   A value that cannot be read is reported as "n/a" (N/E in the LaTeX table) and the reason is
%   printed, so one unreadable property never stops the export.
%
% Inputs:
%   matlabData - Structure with matlabData.models.type(typeId).algorithm(algorithmId).model and .param,
%                as created by MAIN.m (section 2.1).
%   options    - Optional structure with the fields:
%       typeOrder    - Configuration IDs in the column order of the table (four values).
%                      Default [4 3 2 1] = FSLWA-SC, FSLWA-UC, Monopoles-SC, Monopoles-UC.
%       typeLabels   - Label of each configuration ID. Default matlabData.TYPE_LABELS.
%       algorithmIds - Structure with the IDs of the algorithms: fields svr, wknn, mlp and gpr.
%                      Default 1, 2, 3 and 4.
%       outputFolder - Folder for the CSV and LaTeX files. Default '' (no file is written).
%       searchMode   - Search space described by the table: 'auto' (default), 'reduced' or 'full'.
%                      'auto' follows the training conditions (matlabData.optimizationOptions.completeSearch).
%                      'reduced' or 'full' force the text and print a warning when it differs from the
%                      training conditions. The optimizers read only completeSearch; the flag
%                      reducedSearch in MAIN.m is not used by them.
%       textColor    - Color of the caption and of the table text. Default "red" (revised text of the
%                      article, like the other tables of MAIN.m). Use '' or "none" for no color.
%       numberFormat - Format of the numeric values. Default '%.5g' (five significant digits).
%       verbose      - Print the table and a short explanation in the Command Window. Default true.
%
% Outputs:
%   hyperparameterTable - Table of strings with the variables Algorithm, Hyperparameter, Regressor and
%                         one variable per configuration. The search mode of the LaTeX table is stored
%                         in hyperparameterTable.Properties.UserData.searchMode.
%
% Notes:
%   - The search-space texts of the LaTeX table are written in localSearchSpaces and the lists used to
%     check the selected values are in localSearchRanges. They describe the ranges defined in the
%     optimizer functions (the getConstants function of each optimizer); update them there if those
%     ranges change.
%   - Selected values that lie outside the displayed search space are reported (for example, when the
%     cached models were trained with the other search).
%   - The Wk-NN metric and weighting-function IDs are positions in the lists inside
%     wknnFingerprintingPositioning.m (getDistanceMetricFunction and getWknnWeightFunction).
%
% See also: optimizeWknnFingerprintingPositioning, optimizeSvmFingerprintingPositioning,
%   optimizeNeuralNetworkFingerprintingPositioning, optimizeGaussianProcessFingerprintingPositioning.

    if nargin < 2 || isempty(options)
        options = struct();
    end
    typeOrder    = getfieldwithdefault(options, 'typeOrder', [4 3 2 1]);
    algorithmIds = getfieldwithdefault(options, 'algorithmIds', ...
        struct('svr', 1, 'wknn', 2, 'mlp', 3, 'gpr', 4));
    outputFolder = char(getfieldwithdefault(options, 'outputFolder', ''));
    searchMode   = getfieldwithdefault(options, 'searchMode', 'auto');
    if isfield(options, 'textColor')
        textColor = localTextColor(options.textColor);
    else
        textColor = 'red';                                        % For article revision
    end
    numberFormat = char(getfieldwithdefault(options, 'numberFormat', '%.5g'));
    verbose      = getfieldwithdefault(options, 'verbose', true);
    if isfield(options, 'typeLabels') && ~isempty(options.typeLabels)
        typeLabels = string(options.typeLabels);
    else
        typeLabels = string(matlabData.TYPE_LABELS);
    end
    assert(numel(typeOrder) == 4, 'createHyperparameterTable: typeOrder must list four configurations.');
    [searchMode, searchModeSource] = localResolveSearchMode(matlabData, searchMode);

    %% Collect the values of every configuration
    % ==============================================================================================
    columnNames = matlab.lang.makeValidName(cellstr(typeLabels(typeOrder)));     % e.g. FSLWA_SC
    for column = 1:numel(typeOrder)
        entries = localCollectHyperparameters(matlabData, typeOrder(column), algorithmIds, numberFormat);
        if column == 1
            rowLabels = entries(:, 1:3);
            values    = strings(size(entries, 1), numel(typeOrder));
        end
        assert(isequal(entries(:, 1:3), rowLabels), ...
            'createHyperparameterTable: the hyperparameter rows differ between configurations.');
        values(:, column) = entries(:, 4);
    end

    hyperparameterTable = table(rowLabels(:, 1), rowLabels(:, 2), rowLabels(:, 3), ...
        'VariableNames', {'Algorithm', 'Hyperparameter', 'Regressor'});
    for column = 1:numel(typeOrder)
        hyperparameterTable.(columnNames{column}) = values(:, column);
    end
    hyperparameterTable.Properties.UserData = struct('searchMode', char(searchMode));

    %% Report
    % ==============================================================================================
    numberOfUnreadableValues = sum(values == "n/a", 'all');
    if verbose
        fprintf('\nTable 2: Selected hyperparameters (columns in the order of the paper)\n');
        fprintf('Search spaces written in the LaTeX table: %s search (%s).\n', searchMode, searchModeSource);
        disp(hyperparameterTable);
        localReportModelValues(hyperparameterTable);
        disp(strjoin(localNotes(), newline));
    end
    localCheckSelectedInsideRange(hyperparameterTable, searchMode, typeLabels(typeOrder));
    if numberOfUnreadableValues > 0
        fprintf('createHyperparameterTable: %d values could not be read and are shown as n/a.\n', ...
            numberOfUnreadableValues);
    end

    %% Files
    % ==============================================================================================
    if ~isempty(outputFolder)
        if ~isfolder(outputFolder)
            mkdir(outputFolder);
        end
        csvFile = fullfile(outputFolder, 'table2_selectedHyperparameters.csv');
        texFile = fullfile(outputFolder, 'table2_hyperparameters.tex');
        writetable(hyperparameterTable, csvFile);
        localWriteLatexTable(hyperparameterTable, texFile, typeLabels(typeOrder), textColor, searchMode);
        fprintf('Saved %s\n', csvFile);
        fprintf('Saved %s\n', texFile);
    end
end

% ==================================================================================================
% Collection of the selected values
% ==================================================================================================

function entries = localCollectHyperparameters(matlabData, typeId, algorithmIds, numberFormat)
%LOCALCOLLECTHYPERPARAMETERS Rows {algorithm, hyperparameter, regressor, value} of one configuration.
%   The row labels do not depend on the models, so every configuration returns the same rows even when
%   a value cannot be read.

    entries    = strings(0, 4);
    algorithms = matlabData.models.type(typeId).algorithm;

    % --- Wk-NN: one-row table (k, metricId, WeightFunc) returned by the optimizer ------------------
    param = [];
    try
        param = algorithms(algorithmIds.wknn).param;
    catch err
        fprintf('  [Table 2] Could not read the Wk-NN parameters: %s\n', err.message);
    end
    entries = [entries; ...
        localEntry("Wk-NN", "Neighbors k",           "-", @() sprintf('%d', param.k)); ...
        localEntry("Wk-NN", "Distance metric ID",    "-", @() sprintf('%d', param.metricId)); ...
        localEntry("Wk-NN", "Distance metric",       "-", @() localWknnMetricName(param.metricId)); ...
        localEntry("Wk-NN", "Weighting function ID", "-", @() sprintf('%d', param.WeightFunc)); ...
        localEntry("Wk-NN", "Weighting function",    "-", @() localWknnWeightName(param.WeightFunc))];

    % --- SVR: final x and y regressors (fitrsvm) ---------------------------------------------------
    svr = localRegressors(algorithms, algorithmIds.svr);
    entries = [entries; ...
        localEntriesForAxes("SVR", "Kernel",           svr, @(r) string(r.KernelParameters.Function)); ...
        localEntriesForAxes("SVR", "Box constraint C", svr, @(r) sprintf(numberFormat, localSvrBoxConstraint(r))); ...
        localEntriesForAxes("SVR", "Kernel scale",     svr, @(r) sprintf(numberFormat, r.KernelParameters.Scale)); ...
        localEntriesForAxes("SVR", "Epsilon",          svr, @(r) sprintf(numberFormat, r.Epsilon)); ...
        localEntriesForAxes("SVR", "Standardize",      svr, @(r) localYesNo(~isempty(r.Mu)))];

    % --- MLP: final x and y regressors (fitrnet) ---------------------------------------------------
    mlp = localRegressors(algorithms, algorithmIds.mlp);
    entries = [entries; ...
        localEntriesForAxes("MLP", "Hidden layer sizes", mlp, @(r) strjoin(string(r.LayerSizes), '-')); ...
        localEntriesForAxes("MLP", "Activation",         mlp, @(r) strjoin(string(r.Activations), '/')); ...
        localEntriesForAxes("MLP", "L2 penalty lambda",  mlp, @(r) sprintf(numberFormat, r.ModelParameters.Lambda)); ...
        localEntriesForAxes("MLP", "Standardize",        mlp, @(r) localYesNo(~isempty(r.Mu)))];

    % --- GPR: final x and y regressors (fitrgp) ----------------------------------------------------
    gpr = localRegressors(algorithms, algorithmIds.gpr);
    entries = [entries; ...
        localEntriesForAxes("GPR", "Covariance function", gpr, @(r) string(r.KernelFunction)); ...
        localEntriesForAxes("GPR", "Mean basis",          gpr, @(r) string(r.BasisFunction)); ...
        localEntriesForAxes("GPR", "Standardize",         gpr, @(r) localYesNo(~isempty(r.PredictorLocation))); ...
        localEntriesForAxes("GPR", "Fitting method",      gpr, @(r) string(r.FitMethod)); ...
        localEntriesForAxes("GPR", "Prediction method",   gpr, @(r) string(r.PredictMethod)); ...
        localEntriesForAxes("GPR", "Noise SD sigma",      gpr, @(r) sprintf(numberFormat, r.Sigma))];
end

function regressors = localRegressors(algorithms, algorithmId)
%LOCALREGRESSORS Final x and y regressors captured by a stored model handle ({[], []} if unavailable).
%   Each optimizer returns an anonymous function that captures the fitted regressors as bestX, bestY
%   and bestZ, so they can be read from the workspace of the handle without retraining anything.

    regressors = {[], []};
    try
        regressors = localCapturedRegressors(algorithms(algorithmId).model, 3);
    catch err
        fprintf('  [Table 2] Could not read the stored regressors of algorithm %d: %s\n', ...
            algorithmId, err.message);
    end
end

function regressors = localCapturedRegressors(modelHandle, depth)
%LOCALCAPTUREDREGRESSORS Regressors bestX and bestY captured by a handle (or by a handle that it captures).

    if ~isa(modelHandle, 'function_handle')
        error('the stored model is a %s and not a function handle', class(modelHandle));
    end
    handleInfo = functions(modelHandle);
    captured   = handleInfo.workspace{1};
    if isfield(captured, 'bestX') && isfield(captured, 'bestY')
        regressors = {captured.bestX, captured.bestY};
        return
    end

    names = fieldnames(captured);
    if depth > 1
        for k = 1:numel(names)
            if isa(captured.(names{k}), 'function_handle')
                try
                    regressors = localCapturedRegressors(captured.(names{k}), depth - 1);
                    return
                catch
                    % Try the next captured handle.
                end
            end
        end
    end
    error('the model handle does not capture bestX and bestY (captured variables: %s)', ...
        strjoin(string(names), ', '));
end

function entries = localEntriesForAxes(algorithm, name, regressors, valueFcn)
%LOCALENTRIESFORAXES One entry for the x regressor and one for the y regressor.
%   valueFcn receives a fitted regressor and returns the value as text.

    axisNames = ["x", "y"];
    entries   = strings(0, 4);
    for axisIdx = 1:numel(regressors)
        regressor = regressors{axisIdx};
        entries   = [entries; localEntry(algorithm, name, axisNames(axisIdx), @() valueFcn(regressor))]; %#ok<AGROW>
    end
end

function entry = localEntry(algorithm, name, regressor, valueFcn)
%LOCALENTRY One row {algorithm, hyperparameter, regressor, value}; an unreadable value becomes "n/a".

    try
        value = string(valueFcn());
        if ~isscalar(value)
            error('expected one value but got %d', numel(value));
        end
    catch err
        value = "n/a";
        fprintf('  [Table 2] Could not read %s / %s / %s: %s\n', algorithm, name, regressor, err.message);
    end
    entry = [string(algorithm), string(name), string(regressor), value];
end

function boxConstraint = localSvrBoxConstraint(regressor)
%LOCALSVRBOXCONSTRAINT Scalar box constraint C of a fitted fitrsvm regressor.
%   The value selected by the Bayesian optimization (bestPoint of HyperparameterOptimizationResults, as in
%   getParamsFromModel of the SVR optimizer) is used first. If it cannot be read, the BoxConstraint used
%   to train the model (ModelParameters.BoxConstraint) is used. When both can be read and they differ, a
%   warning is printed. The BoxConstraints property is a per-observation vector and is never used as a
%   substitute.

    messages = strings(0, 1);
    fromBestPoint = NaN;
    fromTraining  = NaN;
    try
        fromBestPoint = localBoxConstraintFromBestPoint(regressor);
    catch err
        messages(end + 1, 1) = "bestPoint: " + string(err.message); %#ok<AGROW>
    end
    try
        fromTraining = localBoxConstraintFromModelParameters(regressor);
    catch err
        messages(end + 1, 1) = "ModelParameters.BoxConstraint: " + string(err.message); %#ok<AGROW>
    end

    if isfinite(fromBestPoint)
        boxConstraint = fromBestPoint;
        if isfinite(fromTraining) && abs(fromTraining - fromBestPoint) > 1e-6 * abs(fromBestPoint)
            fprintf(['  [Table 2] SVR box constraint: bestPoint gives %.6g but ModelParameters.BoxConstraint ' ...
                'gives %.6g. The bestPoint value is shown; check it.\n'], fromBestPoint, fromTraining);
        end
    elseif isfinite(fromTraining)
        boxConstraint = fromTraining;
    else
        error('no source gave a positive finite box constraint (%s)', strjoin(messages, '; '));
    end
end

function value = localBoxConstraintFromBestPoint(regressor)
%LOCALBOXCONSTRAINTFROMBESTPOINT Box constraint of the best point of the Bayesian optimization.

    selectedPoint = bestPoint(regressor.HyperparameterOptimizationResults);
    value = localPositiveScalar(selectedPoint.BoxConstraint);
end

function value = localBoxConstraintFromModelParameters(regressor)
%LOCALBOXCONSTRAINTFROMMODELPARAMETERS Box constraint stored in the training parameters of the model.

    value = localPositiveScalar(regressor.ModelParameters.BoxConstraint);
end

function value = localPositiveScalar(candidate)
%LOCALPOSITIVESCALAR The input as a double when it is a positive finite scalar; otherwise an error.

    if ~(isnumeric(candidate) && isscalar(candidate) && isfinite(candidate) && candidate > 0)
        error('the value is not a positive finite scalar');
    end
    value = double(candidate);
end

function text = localYesNo(flag)
%LOCALYESNO "Yes" or "No" for a logical flag.

    if flag
        text = "Yes";
    else
        text = "No";
    end
end

function metricName = localWknnMetricName(metricId)
%LOCALWKNNMETRICNAME Name of the Wk-NN distance metric with the given ID.
%   The ID is the position of the metric in the list inside getDistanceMetricFunction (in
%   wknnFingerprintingPositioning.m). IDs 3 and 4 are Chebyshev and Minkowski with p = 3. The help text
%   of getDistanceMetricFunction lists them in the opposite order, but the list is what is executed.

    metricNames = [ ...
        "Euclidean", "City block (Manhattan)", "Chebyshev", "Minkowski (p = 3)", ...
        "Sorensen (Bray-Curtis)", "Gower", "Soergel", "Kulczynski", "Canberra", "Lorentzian", ...
        "Intersection", "Wave Hedges", "Czekanowski", "Motyka", "Kulczynski (variant)", ...
        "Ruzicka", "Tanimoto", "Inner product (1 - dot product)", "Harmonic mean", "Cosine", ...
        "Kumar-Hassebrook", "Jaccard (quadratic form)", "Jaccard (variant)", "Fidelity", ...
        "Bhattacharyya", "Hellinger", "Matusita", "Squared chord", "Squared Euclidean", ...
        "Pearson chi-square", "Neyman chi-square", "Squared psi", ...
        "Probabilistic symmetric psi", "Divergence", "Clark", "Additive symmetric chi-square", ...
        "Kullback-Leibler", "Jeffreys", "K divergence", "Topsoe", "Jensen-Shannon", ...
        "Jensen difference", "Taneja", "Kumar-Johnson", "Average (mean-based difference)", ...
        "Vicis Wave Hedges", "Vicis symmetric psi^2 (squared min)", ...
        "Vicis symmetric psi^2 (min)", "Vicis symmetric psi^2 (max)", ...
        "Max symmetric chi-square"
        ];
    assert(isscalar(metricId) && metricId >= 1 && metricId <= numel(metricNames) && ...
        metricId == round(metricId), 'Unknown Wk-NN distance metric ID %g.', metricId);
    metricName = metricNames(metricId);
end

function weightName = localWknnWeightName(weightId)
%LOCALWKNNWEIGHTNAME Description of the Wk-NN weighting function with the given ID.
%   The ID is the position in the list inside getWknnWeightFunction. d is the distance to a neighbor and
%   dmin, dmax are the smallest and largest of the k neighbor distances. The linear min-max weights give
%   the farthest neighbor a weight of zero and are all ones when dmin = dmax. With k = 1 the weights are
%   always uniform.

    weightNames = [ ...
        "Uniform", "Linear min-max", "Linear min-max x (dmax+dmin)/(dmax+d)", "exp(-d)", ...
        "exp(-2d)", "exp(-3d)", "exp(-4d)", "Inverse distance 1/(d+0.01)"
        ];
    assert(isscalar(weightId) && weightId >= 1 && weightId <= numel(weightNames) && ...
        weightId == round(weightId), 'Unknown Wk-NN weighting function ID %g.', weightId);
    weightName = weightNames(weightId);
end

function color = localTextColor(value)
%LOCALTEXTCOLOR LaTeX color name from the textColor option ('' means no color).
%   Empty values, false, "none" and "off" switch the color off. true selects red.

    if islogical(value) && isscalar(value)
        if value
            color = 'red';
        else
            color = '';
        end
        return
    end
    if isempty(value)
        color = '';
        return
    end
    color = strtrim(char(string(value)));
    if any(strcmpi(color, {'none', 'off'}))
        color = '';
    end
end

function [searchMode, source] = localResolveSearchMode(matlabData, requestedMode)
%LOCALRESOLVESEARCHMODE Search mode ("reduced" or "full") described by the table.
%   'auto' follows the training conditions stored by MAIN.m in matlabData.optimizationOptions. The
%   optimizers read only completeSearch: false selects the reduced ranges and true the full ranges.

    requestedMode = lower(strtrim(char(string(requestedMode))));
    if ~any(strcmp(requestedMode, {'auto', 'reduced', 'full'}))
        error('createHyperparameterTable:searchMode', ...
            'options.searchMode must be ''auto'', ''reduced'' or ''full'' (received ''%s'').', requestedMode);
    end

    trainedMode   = "";
    trainedSource = "";
    try
        completeSearch = matlabData.optimizationOptions.completeSearch;
        if isscalar(completeSearch) && (islogical(completeSearch) || isnumeric(completeSearch))
            if completeSearch
                trainedMode = "full";
            else
                trainedMode = "reduced";
            end
            trainedSource = "training option completeSearch = " + string(logical(completeSearch));
        end
    catch
        trainedMode = "";
    end

    if strcmp(requestedMode, 'auto')
        if trainedMode == ""
            searchMode = "reduced";
            source = "matlabData.optimizationOptions.completeSearch was not found, so the default of the optimizers is used";
            fprintf('createHyperparameterTable: %s.\n', source);
        else
            searchMode = trainedMode;
            source = trainedSource;
        end
    else
        searchMode = string(requestedMode);
        source = "forced by options.searchMode";
        if trainedMode ~= "" && trainedMode ~= searchMode
            fprintf(['createHyperparameterTable: WARNING - options.searchMode forces the %s search spaces, ' ...
                'but the models were trained with the %s search (%s).\n'], ...
                searchMode, trainedMode, trainedSource);
        end
    end
end

function localReportModelValues(T)
%LOCALREPORTMODELVALUES Count how many of the values read from the fitted models were available.
%   These are the hyperparameters that the optimizers do not return in their parameter tables.

    items = { ...
        "SVR", "Box constraint C"; ...
        "MLP", "Hidden layer sizes"; ...
        "MLP", "L2 penalty lambda"; ...
        "GPR", "Noise SD sigma"};
    fprintf('\nValues read from the fitted models (x and y regressors of the four configurations):\n');
    for k = 1:size(items, 1)
        rows   = T.Algorithm == items{k, 1} & T.Hyperparameter == items{k, 2};
        values = T{rows, 4:width(T)};
        fprintf('  %-4s %-20s %2d of %2d read\n', items{k, 1}, items{k, 2}, ...
            sum(values(:) ~= "n/a"), numel(values));
    end
end

function ranges = localSearchRanges(searchMode)
%LOCALSEARCHRANGES Lists of values allowed by the reduced or the full search (as lower-case text).
%   They are the ranges in the getConstants function of each optimizer. Standardize is "yes" or "no".
%   The reduced SVR search is fitrsvm with OptimizeHyperparameters = 'auto' and its default linear kernel.

    ranges = struct();
    if string(searchMode) == "full"
        ranges.k           = string([1:20 25:5:40]);
        ranges.metricId    = string([1 2 5 7 9 16 18 21]);
        ranges.weightId    = string(1:3);
        ranges.svrKernel   = ["linear", "gaussian", "rbf", "polynomial"];
        ranges.activation  = ["relu", "tanh", "sigmoid", "none"];
        ranges.standardize = ["yes", "no"];
        ranges.gprKernel   = ["squaredexponential", "matern32", "matern52", "exponential", ...
                              "rationalquadratic", "ardmatern32", "ardmatern52", "ardsquaredexponential"];
        ranges.gprBasis    = ["none", "constant", "linear", "purequadratic"];
        ranges.gprFit      = ["none", "exact", "sd", "sr", "fic"];
        ranges.gprPredict  = ["exact", "bcd", "sd", "sr", "fic"];
    else
        ranges.k           = string(1:15);
        ranges.metricId    = string([1 2]);
        ranges.weightId    = "3";
        ranges.svrKernel   = "linear";
        ranges.activation  = ["relu", "tanh"];
        ranges.standardize = "yes";
        ranges.gprKernel   = "squaredexponential";
        ranges.gprBasis    = ["none", "constant", "linear"];
        ranges.gprFit      = "exact";
        ranges.gprPredict  = "exact";
    end
end

function localCheckSelectedInsideRange(T, searchMode, columnLabels)
%LOCALCHECKSELECTEDINSIDERANGE Report the selected values that lie outside the search space of the table.
%   A selected value outside the displayed ranges means that the models were trained with the other
%   search (for example, a cache that was generated with a different completeSearch). Nothing is changed.

    ranges = localSearchRanges(searchMode);
    checks = { ...
        "Wk-NN", "Neighbors k",           ranges.k,           false; ...
        "Wk-NN", "Distance metric ID",    ranges.metricId,    false; ...
        "Wk-NN", "Weighting function ID", ranges.weightId,    false; ...
        "SVR",   "Kernel",                ranges.svrKernel,   false; ...
        "MLP",   "Activation",            ranges.activation,  true; ...
        "MLP",   "Standardize",           ranges.standardize, false; ...
        "GPR",   "Covariance function",   ranges.gprKernel,   false; ...
        "GPR",   "Mean basis",            ranges.gprBasis,    false; ...
        "GPR",   "Standardize",           ranges.standardize, false; ...
        "GPR",   "Fitting method",        ranges.gprFit,      false; ...
        "GPR",   "Prediction method",     ranges.gprPredict,  false};

    problems = strings(0, 1);
    for c = 1:size(checks, 1)
        rows = find(T.Algorithm == checks{c, 1} & T.Hyperparameter == checks{c, 2});
        for r = rows(:).'
            for column = 4:width(T)
                value = lower(strtrim(string(T{r, column})));
                if value == "n/a" || strlength(value) == 0
                    continue
                end
                parts = value;
                if checks{c, 4}
                    parts = split(value, "/");          % one activation per layer, e.g. relu/relu
                end
                if any(~ismember(parts, checks{c, 3}))
                    problems(end + 1, 1) = checks{c, 1} + " / " + checks{c, 2} + " / " + ...
                        T.Regressor(r) + " / " + columnLabels(column - 3) + " = " + value; %#ok<AGROW>
                end
            end
        end
    end

    if ~isempty(problems)
        fprintf(['createHyperparameterTable: WARNING - %d selected values lie outside the %s search space ' ...
            'written in the table. The models may have been trained with the other search ' ...
            '(old cache?):\n'], numel(problems), char(searchMode));
        for k = 1:min(numel(problems), 10)
            fprintf('  %s\n', problems(k));
        end
        if numel(problems) > 10
            fprintf('  ... and %d more.\n', numel(problems) - 10);
        end
    end
end

function notes = localNotes()
%LOCALNOTES Short explanation printed below the table in the Command Window.

    notes = { ...
        'How to read this table:', ...
        '  Columns follow the paper: FSLWA-SC, FSLWA-UC, Monopoles-SC, Monopoles-UC.', ...
        '  SVR, MLP and GPR are listed for the x and y regressors (the 2-D error does not use z).', ...
        '  Wk-NN IDs are positions in getDistanceMetricFunction and getWknnWeightFunction. In the weighting', ...
        '  functions d is the distance to a neighbor and dmin, dmax are the smallest and largest of the k', ...
        '  distances. With k = 1 the weights are always uniform.', ...
        '  Numbers have five significant digits. "n/a" means that the value could not be read.'};
end

% ==================================================================================================
% LaTeX table of the article
% ==================================================================================================

function localWriteLatexTable(T, texFile, typeLabels, textColor, searchMode)
%LOCALWRITELATEXTABLE Write the table of the article (search spaces and selected settings).
%   T is the table returned by createHyperparameterTable. searchMode ("reduced" or "full") selects the
%   text of the search spaces, which is written in localSearchSpaces.

    % --- Search spaces and procedures (text of the third column) -----------------------------------
    searchMode = string(searchMode);
    spaces = localSearchSpaces(searchMode);

    % --- Rows: {algorithm, hyperparameter, search space, text of the four configurations} ----------
    wknnRows = { ...
        "W$k$-NN", "Neighbors $k$", spaces.k, ...
            localRenderSingle(localRowValues(T, "Wk-NN", "Neighbors k", "-"), @localPlainCell); ...
        "", "Distance metric", spaces.metric, ...
            localRenderSingle(localRowValues(T, "Wk-NN", "Distance metric", "-"), @localMetricCell); ...
        "", "Weighting function", spaces.weight, ...
            localRenderSingle(localRowValues(T, "Wk-NN", "Weighting function ID", "-"), @localWeightCell)};

    svrRows = { ...
        "SVR", "Kernel", spaces.svrKernel, ...
            localRenderPair(T, "SVR", "Kernel", @(x, y) localCollapse(localMapSvrKernel(x), localMapSvrKernel(y))); ...
        "", "\hpAxes{Box constraint $C$}", spaces.svrC, ...
            localRenderPair(T, "SVR", "Box constraint C", @localNumberPair); ...
        "", "\hpAxes{Kernel scale $s$}", spaces.svrScale, ...
            localRenderPair(T, "SVR", "Kernel scale", @localNumberPair); ...
        "", "\hpAxes{Epsilon $\epsilon_s$}", spaces.svrEpsilon, ...
            localRenderPair(T, "SVR", "Epsilon", @localNumberPair); ...
        "", "\hpAxes{Standardize predictors}", spaces.svrStandardize, ...
            localRenderPair(T, "SVR", "Standardize", @localTextPairStacked)};

    mlpRows = { ...
        "MLP", "Hidden layers and neurons", spaces.mlpLayers, ...
            localRenderPair(T, "MLP", "Hidden layer sizes", @localTextPairStacked); ...
        "", "Activation", spaces.mlpActivation, ...
            localRenderPair(T, "MLP", "Activation", @(x, y) localCollapse(localMapActivation(x), localMapActivation(y))); ...
        "", "$L_2$ penalty $\lambda$", spaces.mlpLambda, ...
            localRenderPair(T, "MLP", "L2 penalty lambda", @localNumberPair); ...
        "", "Standardize predictors", spaces.mlpStandardize, ...
            localRenderPair(T, "MLP", "Standardize", @localTextPairCollapsed); ...
        "", "Optimizer and stopping criteria", spaces.mlpOptimizer, ...
            ["--", "--", "--", "--"]};

    gprRows = { ...
        "GPR", "Covariance function", spaces.gprKernel, ...
            localRenderPair(T, "GPR", "Covariance function", @(x, y) localCollapse(localMapGprKernel(x), localMapGprKernel(y))); ...
        "", "Mean basis", spaces.gprBasis, ...
            localRenderPair(T, "GPR", "Mean basis", @(x, y) localCollapse(localMapGprBasis(x), localMapGprBasis(y))); ...
        "", "Standardize predictors", spaces.gprStandardize, ...
            localRenderPair(T, "GPR", "Standardize", @localTextPairCollapsed); ...
        "", "Fitting method", spaces.gprFit, ...
            localRenderPair(T, "GPR", "Fitting method", @(x, y) localCollapse(localCapitalize(x), localCapitalize(y))); ...
        "", "Prediction method", spaces.gprPrediction, ...
            localRenderPair(T, "GPR", "Prediction method", @(x, y) localCollapse(localCapitalize(x), localCapitalize(y))); ...
        "", "Gaussian noise SD $\sigma_n$", spaces.gprSigma, ...
            localRenderPair(T, "GPR", "Noise SD sigma", @localNumberPair)};

    groups = {wknnRows, svrRows, mlpRows, gprRows};

    % --- N/E (not exported) cells are explained in the footnote --------------------------------------
    anyNotExported = false;
    for g = 1:numel(groups)
        for r = 1:size(groups{g}, 1)
            anyNotExported = anyNotExported || any(contains(groups{g}{r, 4}, "N/E"));
        end
    end

    % --- Caption, color and column headers -----------------------------------------------------------
    captionText = "Hyperparameter search spaces (" + searchMode + " search) and selected settings. F and M denote FSLWAs and monopoles. SC and UC denote separate- and unified-channel processing, respectively.";
    colorLines = strings(0, 1);
    if ~isempty(textColor)
        captionText = "\textcolor{" + string(textColor) + "}{" + captionText + "}";
        colorLines  = "\color{" + string(textColor) + "}";
    end
    configurationHeaders = strings(1, numel(typeLabels));
    for k = 1:numel(typeLabels)
        configurationHeaders(k) = "\textbf{" + localShortLabel(typeLabels(k)) + "}";
    end

    lines = strings(0, 1);
    lines = [lines; ...
        "% Generated by createHyperparameterTable.m (MAIN.m, section 2.2). Do not edit by hand."; ...
        "% Search spaces shown: " + searchMode + " search (follows the training option completeSearch)."; ...
        "\begin{table}[htbp]"; ...
        "\centering"; ...
        "\caption{" + captionText + "}"; ...
        "\label{table:hyperparameters}"; ...
        "\begingroup"; ...
        colorLines; ...
        "\scriptsize"; ...
        "\setlength{\tabcolsep}{3pt}"; ...
        "\renewcommand{\arraystretch}{1.08}"; ...
        "\newcommand{\hpXY}[2]{\begin{tabular}[t]{@{}c@{}}#1\\#2\end{tabular}}"; ...
        "\newcommand{\hpAxes}[1]{\begin{tabular}[t]{@{}l@{}}#1, $x$\\#1, $y$\end{tabular}}"; ...
        "\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}p{0.184\linewidth}>{\raggedright\arraybackslash}Xcccc@{}}"; ...
        "\toprule"; ...
        "\textbf{Algorithm} & \textbf{Hyperparameter or setting} & \textbf{Search space or procedure} & " ...
            + strjoin(configurationHeaders, " & ") + " \\"; ...
        "\midrule"];

    for g = 1:numel(groups)
        rows = groups{g};
        for r = 1:size(rows, 1)
            if strlength(rows{r, 1}) > 0
                firstCell = rows{r, 1} + " & ";
            else
                firstCell = "& ";
            end
            lines = [lines; firstCell + rows{r, 2} + " & " + rows{r, 3} + " & " ...
                + strjoin(rows{r, 4}, " & ") + " \\"]; %#ok<AGROW>
            if r < size(rows, 1)
                lines = [lines; "\addlinespace[2pt]"]; %#ok<AGROW>
            end
        end
        if g < numel(groups)
            lines = [lines; "\midrule"]; %#ok<AGROW>
        else
            lines = [lines; "\bottomrule"]; %#ok<AGROW>
        end
    end

    note = "Entries for SVR, MLP, and GPR refer to the $x$ and $y$ regressors only; where two values are shown, $x$ is above $y$. " ...
        + "Neighbor distances $d$ are those of the $k$ selected fingerprints, and $d_{\min}$ and $d_{\max}$ are the smallest and largest of them. ";
    if anyNotExported
        note = note + "N/E means not exported, not a value of zero. ";
    end
    note = note + "BO denotes Bayesian optimization; SE, squared exponential; ARD, automatic relevance determination.";

    lines = [lines; ...
        "\end{tabularx}"; ...
        "\par\smallskip"; ...
        "\parbox{\linewidth}{\raggedright\scriptsize " + note + "}"; ...
        "\endgroup"; ...
        "\end{table}"];

    [fileId, message] = fopen(texFile, 'w', 'n', 'UTF-8');
    assert(fileId >= 0, 'Could not open the LaTeX output: %s', message);
    closeFile = onCleanup(@() fclose(fileId)); %#ok<NASGU>
    for k = 1:numel(lines)
        fprintf(fileId, '%s\n', lines(k));
    end
end

function spaces = localSearchSpaces(searchMode)
%LOCALSEARCHSPACES Text of the third column of the table for the reduced or the full search.
%   The values are the ranges in the getConstants function of each optimizer and the options of fitrsvm,
%   fitrnet and fitrgp used in the optimizers. Rows whose search space is the same in both searches
%   (Bayesian-optimization ranges of C, s, epsilon, layers, lambda and sigma_n) are written once.

    isFull = string(searchMode) == "full";
    spaces = struct();

    % --- Same in the reduced and in the full search -------------------------------------------------
    spaces.svrC = "BO over $[10^{-3},10^3]$ on a log scale.";
    spaces.svrScale = "BO over $[10^{-3},10^3]$ on a log scale for each coordinate.";
    spaces.svrEpsilon = "BO on a log scale over $[10^{-3},10^2]\,\mathrm{IQR}(y_j)/1.349$ for each coordinate $j$.";
    spaces.mlpLayers = "BO of \texttt{LayerSizes} selects 1--3 layers with 1--300 neurons per layer on a log scale.";
    spaces.mlpLambda = "BO over $[10^{-5},10^5]/N_{\mathrm{fit}}$ on a log scale.";
    spaces.mlpOptimizer = "\texttt{fitrnet} defaults to L-BFGS with at most 1000 iterations. Gradient, loss and step tolerances are $10^{-6}$.";
    spaces.gprSigma = "Inner BO varies only $\sigma_n$ by default. The log-scale range is $[10^{-4},\max(10^{-3},10\,\mathrm{std}(y_j))]$. Each regressor has its own noise variance.";

    if isFull
        % --- Full search --------------------------------------------------------------------------------
        spaces.k = "$\{1,\ldots,20,25,30,35,40\}$. The smallest training fold bounds $k$.";
        spaces.metric = "Euclidean (1), city block (2), S{\o}rensen (5), Soergel (7), Canberra (9), Ruzicka (16), inner product (18), Kumar--Hassebrook (21). Numbers in parentheses are the code IDs.";
        spaces.weight = "ID~1 (uniform), ID~2 (linear min--max), ID~3 (ID~2 times $(d_{\max}+d_{\min})/(d_{\max}+d)$).";
        spaces.svrKernel = "Linear, Gaussian and cubic polynomial, selected by the outer grid.";
        spaces.svrStandardize = "On or off, selected by the outer grid.";
        spaces.mlpActivation = "ReLU, $\tanh$, sigmoid and identity.";
        spaces.mlpStandardize = "On or off.";
        spaces.gprKernel = "SE, exponential, Mat\'ern $3/2$ and $5/2$, rational quadratic, and ARD variants of SE and of both Mat\'ern kernels.";
        spaces.gprBasis = "None, constant, linear or pure quadratic. No explicit target centering.";
        spaces.gprStandardize = "On or off.";
        spaces.gprFit = "\texttt{none}, \texttt{exact}, \texttt{sd}, \texttt{sr} and \texttt{fic}.";
        spaces.gprPrediction = "\texttt{exact}, \texttt{bcd}, \texttt{sd}, \texttt{sr} and \texttt{fic}.";
    else
        % --- Reduced search -----------------------------------------------------------------------------
        spaces.k = "$\{1,\ldots,15\}$. The smallest training fold bounds $k$.";
        spaces.metric = "Euclidean (1) and city block (2). Numbers in parentheses are the code IDs.";
        spaces.weight = "ID~3 only (linear min--max weight times $(d_{\max}+d_{\min})/(d_{\max}+d)$).";
        spaces.svrKernel = "Linear, the default of \texttt{fitrsvm} with \texttt{auto} hyperparameter optimization.";
        spaces.svrStandardize = "On or off, selected by \texttt{auto}.";
        spaces.mlpActivation = "ReLU and $\tanh$.";
        spaces.mlpStandardize = "Always on.";
        spaces.gprKernel = "SE.";
        spaces.gprBasis = "None, constant or linear. No explicit target centering.";
        spaces.gprStandardize = "Always on.";
        spaces.gprFit = "\texttt{exact}.";
        spaces.gprPrediction = "\texttt{exact}.";
    end
end

function values = localRowValues(T, algorithm, hyperparameter, regressor)
%LOCALROWVALUES Text of one row of the table for the four configurations (1-by-4 string array).

    rowIdx = find(T.Algorithm == algorithm & T.Hyperparameter == hyperparameter & T.Regressor == regressor);
    assert(isscalar(rowIdx), 'createHyperparameterTable: expected one row for %s / %s / %s.', ...
        algorithm, hyperparameter, regressor);
    values = string(T{rowIdx, 4:width(T)});
end

function cells = localRenderSingle(rowValues, cellFcn)
%LOCALRENDERSINGLE LaTeX text of a row without x and y regressors.

    cells = strings(1, numel(rowValues));
    for k = 1:numel(rowValues)
        cells(k) = cellFcn(rowValues(k));
    end
end

function cells = localRenderPair(T, algorithm, hyperparameter, cellFcn)
%LOCALRENDERPAIR LaTeX text of a row with an x regressor and a y regressor.
%   cellFcn(x, y) receives the two values of one configuration and returns the text of its cell.

    xValues = localRowValues(T, algorithm, hyperparameter, "x");
    yValues = localRowValues(T, algorithm, hyperparameter, "y");
    cells   = strings(1, numel(xValues));
    for k = 1:numel(xValues)
        cells(k) = cellFcn(xValues(k), yValues(k));
    end
end

% --- Cell texts ------------------------------------------------------------------------------------

function tf = localIsNotExported(value)
%LOCALISNOTEXPORTED True for a value that could not be read ("n/a") or is empty.

    tf = any(strcmpi(strtrim(value), ["n/a", "", "nan"]));
end

function text = localPlainCell(value)
%LOCALPLAINCELL Value as it is, or N/E.

    if localIsNotExported(value)
        text = "N/E";
    else
        text = strtrim(value);
    end
end

function text = localWeightCell(value)
%LOCALWEIGHTCELL Weighting-function ID, written as ID~3 in LaTeX.

    if localIsNotExported(value)
        text = "N/E";
    else
        text = "ID~" + strtrim(value);
    end
end

function text = localMetricCell(value)
%LOCALMETRICCELL Short LaTeX name of the selected distance metric.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    switch char(strtrim(value))
        case 'Euclidean'
            text = "Euclidean";
        case 'City block (Manhattan)'
            text = "City block";
        case 'Sorensen (Bray-Curtis)'
            text = "S{\o}rensen";
        case 'Soergel'
            text = "Soergel";
        case 'Canberra'
            text = "Canberra";
        case 'Ruzicka'
            text = "Ruzicka";
        case 'Inner product (1 - dot product)'
            text = "Inner product";
        case 'Kumar-Hassebrook'
            text = "Kumar--Hassebrook";
        otherwise
            text = localEscapeText(strtrim(value));
    end
end

function text = localTexNumber(value)
%LOCALTEXNUMBER Number as LaTeX text: 1.2346e-05 becomes $1.2346\times10^{-5}$.

    value = char(strtrim(value));
    ePosition = find(lower(value) == 'e', 1);
    text = string(value);
    if isempty(ePosition) || ePosition == 1 || ePosition == numel(value)
        return
    end
    mantissa = str2double(value(1:ePosition - 1));
    exponent = str2double(value(ePosition + 1:end));
    if isnan(mantissa) || isnan(exponent)
        return
    end
    text = "$" + string(value(1:ePosition - 1)) + "\times10^{" + string(sprintf('%d', exponent)) + "}$";
end

function text = localNumberCell(value)
%LOCALNUMBERCELL Numeric value as LaTeX text, or N/E.

    if localIsNotExported(value)
        text = "N/E";
    else
        text = localTexNumber(value);
    end
end

function text = localStack(x, y)
%LOCALSTACK Two values one above the other (x above y) in one table cell.

    text = "\hpXY{" + x + "}{" + y + "}";
end

function text = localCollapse(x, y)
%LOCALCOLLAPSE One value when x and y coincide, otherwise both stacked.

    if x == y
        text = x;
    else
        text = localStack(x, y);
    end
end

function text = localNumberPair(x, y)
%LOCALNUMBERPAIR Numeric values of the x and y regressors, stacked. A single N/E if neither was exported.

    a = localNumberCell(x);
    b = localNumberCell(y);
    if a == "N/E" && b == "N/E"
        text = "N/E";
    else
        text = localStack(a, b);
    end
end

function text = localTextPairStacked(x, y)
%LOCALTEXTPAIRSTACKED Text values of the x and y regressors, stacked. A single N/E if neither was read.

    a = localPlainCell(x);
    b = localPlainCell(y);
    if a == "N/E" && b == "N/E"
        text = "N/E";
    else
        text = localStack(a, b);
    end
end

function text = localTextPairCollapsed(x, y)
%LOCALTEXTPAIRCOLLAPSED Text values of the x and y regressors; one value when they coincide.

    text = localCollapse(localPlainCell(x), localPlainCell(y));
end

function text = localCapitalize(value)
%LOCALCAPITALIZE First letter in upper case, or N/E.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    value = char(strtrim(value));
    text  = string([upper(value(1)), value(2:end)]);
end

function text = localMapSvrKernel(value)
%LOCALMAPSVRKERNEL Name of the SVR kernel (KernelParameters.Function) in the table.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    switch char(lower(strtrim(value)))
        case 'linear'
            text = "Linear";
        case {'gaussian', 'rbf'}
            text = "Gaussian";
        case 'polynomial'
            text = "Cubic polynomial";
        otherwise
            text = strtrim(value);
    end
end

function text = localMapActivation(value)
%LOCALMAPACTIVATION Name of the MLP activation function in the table.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    switch char(lower(strtrim(value)))
        case 'relu'
            text = "ReLU";
        case 'tanh'
            text = "$\tanh$";
        case 'sigmoid'
            text = "Sigmoid";
        case 'none'
            text = "Identity";
        otherwise
            text = strtrim(value);
    end
end

function text = localMapGprKernel(value)
%LOCALMAPGPRKERNEL Name of the GPR covariance function (KernelFunction) in the table.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    switch char(lower(strtrim(value)))
        case 'squaredexponential'
            text = "SE";
        case 'exponential'
            text = "Exponential";
        case 'matern32'
            text = "Mat\'ern $3/2$";
        case 'matern52'
            text = "Mat\'ern $5/2$";
        case 'rationalquadratic'
            text = "Rational quadratic";
        case 'ardsquaredexponential'
            text = "ARD SE";
        case 'ardexponential'
            text = "ARD exponential";
        case 'ardmatern32'
            text = "ARD Mat\'ern $3/2$";
        case 'ardmatern52'
            text = "ARD Mat\'ern $5/2$";
        case 'ardrationalquadratic'
            text = "ARD rational quadratic";
        otherwise
            text = strtrim(value);
    end
end

function text = localMapGprBasis(value)
%LOCALMAPGPRBASIS Name of the GPR mean basis (BasisFunction) in the table.

    if localIsNotExported(value)
        text = "N/E";
        return
    end
    switch char(lower(strtrim(value)))
        case 'none'
            text = "None";
        case 'constant'
            text = "Constant";
        case 'linear'
            text = "Linear";
        case 'purequadratic'
            text = "Pure quadratic";
        otherwise
            text = strtrim(value);
    end
end

function short = localShortLabel(label)
%LOCALSHORTLABEL Short column label: FSLWA-SC becomes F-SC and Monopoles-UC becomes M-UC.

    parts = split(string(label), "-");
    if numel(parts) == 2
        initial = char(parts(1));
        short   = string(initial(1)) + "-" + parts(2);
    else
        short = string(label);
    end
end

function text = localEscapeText(value)
%LOCALESCAPETEXT Escape the characters of a plain text that LaTeX treats as special.

    text = string(value);
    text = strrep(text, "&", "\&");
    text = strrep(text, "%", "\%");
    text = strrep(text, "_", "\_");
    text = strrep(text, "#", "\#");
    text = strrep(text, "^", "\^{}");
end
