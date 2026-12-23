function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, timing] = ...
        optimizeSvmFingerprintingPositioning(inputTraining, inputTest, ...
        outputTraining, outputTest, optimizationOptions)
%OPTIMIZESVMFINGERPRINTINGPOSITIONING Optimize SVM positioning and time three stages.
%
%   [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, timing] = ...
%       optimizeSvmFingerprintingPositioning(inputTraining, inputTest, ...
%       outputTraining, outputTest, optimizationOptions)
%
%   Train one regression model for each coordinate [x y z]. Preserve the
%   original selection protocol: configurations are ranked using inputTest
%   and outputTest. These evaluation data therefore participate in selection.
%
%   Inputs and options
%   ------------------
%   inputTraining/inputTest: N-by-D numeric predictor matrices.
%   outputTraining/outputTest: corresponding N-by-3 coordinates in meters.
%   optimizationOptions is optional. Search options and defaults:
%       completeSearch          false  Enumerate kernel/standardization pairs.
%       allowXYZvariability     true   Allow a different pair for each axis.
%       kFolds                  10     Bayesian-optimization CV folds.
%       maxTime                 10     Optimization time limit per axis (s).
%       maxObjectiveEvaluations 30     Optimization evaluation limit per axis.
%       acquisitionFunctionName 'expected-improvement-plus'
%       useParallel             false  Parallel Bayesian optimization.
%       rngSeed                 1      Random number generator seed.
%       showPlots               false
%       verbose                 0
%   Three independent timing options default to false:
%       measureHyperparameterSelectionTime
%       measureFinalTrainingTime
%       measureTestTime
%   The legacy measureComputationalTime option supplies measureTestTime when
%   the latter is absent or empty. An explicit measureTestTime takes precedence.
%
%   Search modes
%   ------------
%   completeSearch=true enumerates kernel and standardization choices and
%   tunes BoxConstraint, Epsilon, and KernelScale separately for each axis.
%   completeSearch=false retains the original fitrsvm 'auto' search with its
%   default linear kernel. Standardize is also tuned in MATLAB R2023b onward.
%   The reduced grid values are not passed to fitrsvm in this original mode.
%
%   Outputs
%   -------
%   The first five outputs retain their roles. allResults has the original
%   19 columns; timing columns are populated only for the selected row.
%   bestParameters contains the selected 12 grid/model-description columns.
%   bestResult contains seven error/inference metrics plus the two stage times.
%   bestModel is a function handle returning N-by-3 predictions.
%   bestErrorDistribution is returned by computePositioningError on the test data.
%   The additional timing output contains:
%       HyperparameterSelectionTime_s : Median duration of the complete search.
%       FinalTrainingTime_s           : Median duration of three fixed-parameter fits.
%       TestSampleTimes_s             : Ntest-by-1 per-sample inference times.
%       MeanTime_s, StdTime_s          : Mean/std across those test samples.
%       FinalTrainingTimeStatus       : Training timing status.
%   Disabled measurements are NaN, including every entry of TestSampleTimes_s.
%
%   Timing boundaries
%   -----------------
%   Selection timing repeats the grid, Bayesian search, candidate fitting,
%   evaluation, and ranking. It includes fits required by optimization but no
%   nested timing calls. Diagnostic plots/logging are disabled in repetitions.
%   Training timing refits all three selected models without hyperparameter
%   optimization or cross-validation. The original selected models are retained.
%   Each test-sample time is timeit's median for one query; mean/std describe
%   variation across queries, not across timeit's internal repetitions.
%   These are independent benchmarks, not additive partitions of one run.
%   All reported times are seconds. Selection timing can repeat expensive work.
%
%   Dependencies
%   ------------
%   Statistics and Machine Learning Toolbox and Parallel Computing Toolbox;
%   normalizeOptimizerTimingOptions, benchmarkOptimizerStage,
%   evaluateOptimizerTestSamples, estimatePositionUsingXyzMachineLearningBasedModels,
%   and computePositioningError. The latter must return a five-element summary
%   in this order: [Pct50_m, Pct90_m, Pct99_m, Mean_m, Std_m].
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if nargin < 5 || isempty(optimizationOptions)
        optimizationOptions = struct();
    end
    flags = normalizeOptimizerTimingOptions(optimizationOptions);
    opt = setDefaultOptions(optimizationOptions);
    validateInputs(inputTraining, outputTraining, inputTest, outputTest);

    %% Normal hyperparameter selection
    % ==============================================================================================
    selected = selectSvmHyperparameters( ...
        inputTraining, inputTest, outputTraining, outputTest, opt);
    allResults = selected.allResults;
    bestParameters = selected.bestParameters;
    bestX = selected.models.x;
    bestY = selected.models.y;
    bestZ = selected.models.z;
    bestModel = @(X) estimatePositionUsingXyzMachineLearningBasedModels(bestX, bestY, bestZ, X);

    timing = struct( ...
        'HyperparameterSelectionTime_s', NaN, ...
        'inalTrainingTime_s', NaN, ...
        'TestSampleTimes_s', nan(size(inputTest, 1), 1), ...
        'MeanTime_s', NaN, ...
        'StdTime_s', NaN, ...
        'FinalTrainingTimeStatus', "disabled");

    %% Optional hyperparameter-selection benchmark
    % ==============================================================================================
    if flags.measureHyperparameterSelectionTime
        benchmarkOptions = opt;
        benchmarkOptions.showPlots = false;
        benchmarkOptions.verbose = 0;
        selectionFcn = @() selectSvmHyperparameters( ...
            inputTraining, inputTest, outputTraining, outputTest, benchmarkOptions);
        timing.HyperparameterSelectionTime_s = benchmarkOptimizerStage(selectionFcn, 1);
    end

    %% Optional final-training benchmark
    % ==============================================================================================
    if flags.measureFinalTrainingTime
        parameters = struct( ...
            'x', getParamsFromModel(bestX), ...
            'y', getParamsFromModel(bestY), ...
            'z', getParamsFromModel(bestZ));
        trainingFcn = @() trainFinalModels(inputTraining, outputTraining, parameters);
        timing.FinalTrainingTime_s = benchmarkOptimizerStage(trainingFcn, 1);
        timing.FinalTrainingTimeStatus = "measured";
    end

    %% Test predictions and optional per-sample timing
    % ==============================================================================================
    [predictions, sampleTimes_s] = evaluateOptimizerTestSamples( ...
        bestModel, inputTest, flags.measureTestTime);
    bestErrorDistribution = computePositioningError(predictions, outputTest);
    timing.TestSampleTimes_s = sampleTimes_s;
    timing.MeanTime_s = mean(sampleTimes_s);
    timing.StdTime_s = std(sampleTimes_s);

    allResults.MeanTime_s(selected.bestIdx) = timing.MeanTime_s;
    allResults.StdTime_s(selected.bestIdx) = timing.StdTime_s;
    bestResult = allResults(selected.bestIdx, end-6:end);
    bestResult.HyperparameterSelectionTime_s = timing.HyperparameterSelectionTime_s;
    bestResult.FinalTrainingTime_s = timing.FinalTrainingTime_s;
end


%% Local functions
% ==================================================================================================

function selected = selectSvmHyperparameters( ...
        inputTraining, inputTest, outputTraining, outputTest, opt)
%SELECTSVMHYPERPARAMETERS Execute the grid, Bayesian search, evaluation, and ranking.
%
%   This stage contains no timing calls. fitrsvm returns full-data fitted models
%   as part of its optimization; these fits necessarily belong to this stage.
%   Preserve the original use of the supplied evaluation data for ranking.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    defs = getConstants();
    rng(opt.rngSeed, 'twister');

    %% Hyperparameter grid
    % ==========================================================================================
    if opt.completeSearch
        kernelFunctionList = defs.kernelFunction.completeRange;
        standardizeList = defs.standardization.completeRange;
    else
        kernelFunctionList = defs.kernelFunction.reducedRange;
        standardizeList = defs.standardization.reducedRange;
    end

    if opt.allowXYZvariability
        % -- Independent kernel/standardization pairs for each axis ----------------------------
        [kernelFunctionListGridX, kernelFunctionListGridY, kernelFunctionListGridZ, ...
            standardizeListGridX, standardizeListGridY, standardizeListGridZ] = ndgrid( ...
            kernelFunctionList, kernelFunctionList, kernelFunctionList, ...
            standardizeList, standardizeList, standardizeList);

        kernelFunctionListVecX = kernelFunctionListGridX(:);
        kernelFunctionListVecY = kernelFunctionListGridY(:);
        kernelFunctionListVecZ = kernelFunctionListGridZ(:);
        standardizeListGridX = standardizeListGridX(:);
        standardizeListGridY = standardizeListGridY(:);
        standardizeListGridZ = standardizeListGridZ(:);
    else
        % -- Shared kernel/standardization pair across all axes --------------------------------
        [kernelFunctionListGrid, standardizeListGrid] = ndgrid( ...
            kernelFunctionList, standardizeList);

        kernelFunctionListVecX = kernelFunctionListGrid(:);
        kernelFunctionListVecY = kernelFunctionListGrid(:);
        kernelFunctionListVecZ = kernelFunctionListGrid(:);
        standardizeListGridX = standardizeListGrid(:);
        standardizeListGridY = standardizeListGrid(:);
        standardizeListGridZ = standardizeListGrid(:);
    end

    nComb = numel(kernelFunctionListVecX);
    models = repmat(struct('x', [], 'y', [], 'z', []), nComb, 1);

    %% Model optimization and evaluation
    % ==========================================================================================
    % -- Data shared with parallel workers -----------------------------------------------------
    ITConst = parallel.pool.Constant(inputTraining);
    OTConst = parallel.pool.Constant(outputTraining);
    XTestC = parallel.pool.Constant(inputTest);
    YTestC = parallel.pool.Constant(outputTest);

    rows_numeric = cell(nComb, 1);
    rows_string = cell(nComb, 1);

    parfor idx = 1:nComb
        inputTraining_i = ITConst.Value;
        outputTraining_i = OTConst.Value;
        inputTest_i = XTestC.Value;
        outputTest_i = YTestC.Value;

        kernelFunctionX = kernelFunctionListVecX(idx);
        kernelFunctionY = kernelFunctionListVecY(idx);
        kernelFunctionZ = kernelFunctionListVecZ(idx);
        standardizeX = standardizeListGridX(idx);
        standardizeY = standardizeListGridY(idx);
        standardizeZ = standardizeListGridZ(idx);

        % -- Cross-validation and Bayesian optimization options --------------------------------
        c = cvpartition(size(inputTraining_i, 1), 'KFold', opt.kFolds);
        hoOpts = struct( ...
            'CVPartition', c, ...
            'AcquisitionFunctionName', opt.acquisitionFunctionName, ...
            'MaxObjectiveEvaluations', opt.maxObjectiveEvaluations, ...
            'MaxTime', opt.maxTime, ...
            'Verbose', opt.verbose, ...
            'ShowPlots', opt.showPlots, ...
            'UseParallel', opt.useParallel);

        [xMdl, xParams] = trainAxis(inputTraining_i, outputTraining_i(:, 1), ...
            kernelFunctionX, standardizeX, opt.completeSearch, hoOpts);
        [yMdl, yParams] = trainAxis(inputTraining_i, outputTraining_i(:, 2), ...
            kernelFunctionY, standardizeY, opt.completeSearch, hoOpts);
        [zMdl, zParams] = trainAxis(inputTraining_i, outputTraining_i(:, 3), ...
            kernelFunctionZ, standardizeZ, opt.completeSearch, hoOpts);

        models(idx).x = xMdl;
        models(idx).y = yMdl;
        models(idx).z = zMdl;

        % Candidate evaluation is part of selection; it is never timed separately here.
        est = estimatePositionUsingXyzMachineLearningBasedModels( ...
            xMdl, yMdl, zMdl, inputTest_i);

        err = computePositioningError(est, outputTest_i);

        rows_numeric{idx} = [ ...
            xParams.KernelScale, xParams.Epsilon, xParams.Standardize, ...
            yParams.KernelScale, yParams.Epsilon, yParams.Standardize, ...
            zParams.KernelScale, zParams.Epsilon, zParams.Standardize, ...
            err.summary(:).', NaN, NaN];
        rows_string{idx} = [string(xParams.KernelFunction), ...
            string(yParams.KernelFunction), string(zParams.KernelFunction)];
    end

    %% Results and selected models
    % ==========================================================================================
    rows_string = vertcat(rows_string{:});
    rows_numeric = cell2mat(rows_numeric);

    allResults = table( ...
        rows_string(:, 1), rows_numeric(:, 1), rows_numeric(:, 2), rows_numeric(:, 3), ...
        rows_string(:, 2), rows_numeric(:, 4), rows_numeric(:, 5), rows_numeric(:, 6), ...
        rows_string(:, 3), rows_numeric(:, 7), rows_numeric(:, 8), rows_numeric(:, 9), ...
        rows_numeric(:, 10), rows_numeric(:, 11), rows_numeric(:, 12), ...
        rows_numeric(:, 13), rows_numeric(:, 14), rows_numeric(:, 15), ...
        rows_numeric(:, 16), 'VariableNames', defs.allResultsTableFields);


    [bestMean, bestIdx] = min(allResults.Mean_m);
    if isempty(bestIdx) || ~isfinite(bestMean)
        error('optimizeSvmFingerprintingPositioning:NoValidResult', ...
            'No configuration produced a finite mean positioning error.');
    end

    selected = struct();
    selected.allResults = allResults;
    selected.bestIdx = bestIdx;
    selected.bestParameters = allResults(bestIdx, 1:12);
    selected.models = models(bestIdx);
end


function defs = getConstants()
%GETCONSTANTS Define only the constants used by this SVM optimizer.
%
%   defs = getConstants() returns the kernel/standardization search ranges
%   and the ordered column names for allResults. This local function removes
%   the dependency on the project's external getConstants.m file.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    % -- Complete and reduced search ranges --------------------------------------------------------
    defs.kernelFunction.completeRange = ["linear", "gaussian", "polynomial"];
    defs.standardization.completeRange = [true, false];
    defs.kernelFunction.reducedRange = "gaussian";
    defs.standardization.reducedRange = true;

    % -- Result columns ----------------------------------------------------------------------------
    defs.allResultsTableFields = { ...
        'xKernel', 'xKernelScale', 'xEpsilon', 'xStandardize', ...
        'yKernel', 'yKernelScale', 'yEpsilon', 'yStandardize', ...
        'zKernel', 'zKernelScale', 'zEpsilon', 'zStandardize', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};
end


function opt = setDefaultOptions(optIn)
%SETDEFAULTOPTIONS Fill unspecified options with their default values.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    opt = struct( ...
        'completeSearch', false, ...
        'allowXYZvariability', true, ...
        'kFolds', 10, ...
        'maxTime', 10, ...
        'maxObjectiveEvaluations', 30, ...
        'acquisitionFunctionName', 'expected-improvement-plus', ...
        'useParallel', false, ...
        'rngSeed', 1, ...
        'showPlots', false, ...
        'verbose', 0);

    fn = fieldnames(optIn);
    for k = 1:numel(fn)
        opt.(fn{k}) = optIn.(fn{k});
    end
end


function validateInputs(trainX, trainY, testX, testY)
%VALIDATEINPUTS Check predictor types and compatible input/output dimensions.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    assert(ismatrix(trainX) && isnumeric(trainX), ...
        'inputTraining must be a numeric matrix.');
    assert(ismatrix(testX) && isnumeric(testX), ...
        'inputTest must be a numeric matrix.');
    assert(size(trainX, 2) == size(testX, 2), ...
        'Feature dimension mismatch between inputTraining and inputTest.');
    assert(size(trainY, 2) == 3 && size(testY, 2) == 3, ...
        'outputTraining/outputTest must be N-by-3 [x y z].');
    assert(size(trainX, 1) == size(trainY, 1), ...
        'inputTraining and outputTraining must have the same number of rows.');
    assert(size(testX, 1) == size(testY, 1), ...
        'inputTest and outputTest must have the same number of rows.');
end


function [mdl, p] = trainAxis(trainX, trainY, kernel, standardize, isCompleteSearch, hoOpts)
%TRAINAXIS Optimize and train one coordinate model.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if isCompleteSearch
        % Fix the kernel and standardization; optimize the other parameters.
        optHypers = {'BoxConstraint', 'Epsilon', 'KernelScale'};
        args = { ...
            'KernelFunction', char(kernel), ...
            'Standardize', logical(standardize), ...
            'OptimizeHyperparameters', optHypers, ...
            'HyperparameterOptimizationOptions', hoOpts};
    else
        % Preserve fitrsvm's automatic search and default linear kernel.
        args = { ...
            'OptimizeHyperparameters', 'auto', ...
            'HyperparameterOptimizationOptions', hoOpts};
    end

    mdl = fitrsvm(trainX, trainY, args{:});
    p = getParamsFromModel(mdl);
end


function p = getParamsFromModel(mdl)
%GETPARAMSFROMMODEL Extract the parameters used by an optimized SVM model.
%
%   mdl must be a model returned by trainAxis. bestPoint uses the same
%   selection criterion as fitrsvm and provides the scalar BoxConstraint.
%   The per-observation BoxConstraints vector is not a substitute: duplicate
%   observations can change its individual entries.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    selectedPoint = bestPoint(mdl.HyperparameterOptimizationResults);

    p = struct( ...
        'KernelFunction', char(mdl.KernelParameters.Function), ...
        'KernelScale', mdl.KernelParameters.Scale, ...
        'BoxConstraint', selectedPoint.BoxConstraint, ...
        'Epsilon', mdl.Epsilon, ...
        'Standardize', ~isempty(mdl.Mu));
end


function models = trainFinalModels(trainX, trainY, parameters)
%TRAINFINALMODELS Train three SVM models with the selected fixed parameters.
%
%   Each call trains x, y, and z sequentially on the supplied training data.
%   No cross-validation or hyperparameter search is performed. Polynomial
%   kernels retain fitrsvm's default order of 3, as in trainAxis.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    axisNames = {'x', 'y', 'z'};
    models = struct('x', [], 'y', [], 'z', []);

    for axisIdx = 1:3
        p = parameters.(axisNames{axisIdx});
        models.(axisNames{axisIdx}) = fitrsvm(trainX, trainY(:, axisIdx), ...
            'KernelFunction', p.KernelFunction, ...
            'KernelScale', p.KernelScale, ...
            'BoxConstraint', p.BoxConstraint, ...
            'Epsilon', p.Epsilon, ...
            'Standardize', p.Standardize);
    end
end
