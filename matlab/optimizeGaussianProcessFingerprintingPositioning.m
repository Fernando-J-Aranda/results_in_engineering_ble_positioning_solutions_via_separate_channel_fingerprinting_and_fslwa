function [allResults, bestResult, bestModel, bestParameters, ...
        bestErrorDistribution, resultsStructure, timing] = ...
        optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, ...
        outputTraining, outputTest, optimizationOptions)
%OPTIMIZEGAUSSIANPROCESSFINGERPRINTINGPOSITIONING Optimize GPR positioning models.
%
%   [allResults, bestResult, bestModel, bestParameters, ...
%       bestErrorDistribution, resultsStructure, timing] = ...
%       optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, ...
%       outputTraining, outputTest, optimizationOptions)
%
%   Select GPR configurations using k-fold validation on the training data,
%   train the selected x/y/z models on all training samples, and evaluate them
%   on the independent test set. Constants are defined locally in this file.
%
%   Inputs
%   ------
%   inputTraining  : Ntrain-by-D numeric predictor matrix.
%   inputTest      : Ntest-by-D numeric predictor matrix.
%   outputTraining : Ntrain-by-3 coordinates [x y z], in meters.
%   outputTest     : Ntest-by-3 coordinates [x y z], in meters.
%   optimizationOptions : Optional structure. Timing flags default to false:
%       measureHyperparameterSelectionTime  Benchmark the complete selection.
%       measureFinalTrainingTime            Benchmark fixed-parameter fitting.
%       measureTestTime                     Benchmark each test prediction.
%   measureComputationalTime is a legacy alias for measureTestTime. An explicit
%   measureTestTime value takes precedence. Other important defaults are:
%       completeSearch                   false
%       allowXYZvariability              false
%       kFolds                           5 (limited to training sample count)
%       bayesoptKFolds                   5
%       optimizeRemainingHyperparameters true
%       gprOptimizeHyperparameters       "Sigma"
%       maxTime                          5 seconds per axis during validation
%       maxObjectiveEvaluations          [] (use the Bayesian optimizer default)
%       rngSeed                          [] (do not reset the random generator)
%       maxCombinations                  1e6
%   Final-stage Bayesian optimization retains four times the validation-stage
%   time/evaluation budget. normalizeGprOptions defines the remaining options.
%
%   Outputs
%   -------
%   The first six outputs retain their existing roles:
%   allResults : CV table with 15 grid parameters and seven error/timing columns.
%       MeanTime_s/StdTime_s remain NaN during cross-validation.
%   bestResult : Test error metrics, MeanTime_s, StdTime_s,
%       HyperparameterSelectionTime_s, and FinalTrainingTime_s.
%   bestModel : Function handle returning N-by-3 predictions.
%   bestParameters : One-row table with the selected 15 grid parameters.
%   bestErrorDistribution : computePositioningError output for the test set.
%   resultsStructure : Options, CV details, selected models, and timing details.
%   timing : Structure with HyperparameterSelectionTime_s, FinalTrainingTime_s,
%       TestSampleTimes_s, MeanTime_s, StdTime_s, and FinalTrainingTimeStatus.
%       TestSampleTimes_s is an Ntest-by-1 vector in inputTest row order.
%       MeanTime_s and StdTime_s summarize this vector across test samples.
%       Each disabled measurement is NaN; disabled test timing returns a NaN
%       vector. Timing switches do not disable model selection or prediction.
%
%   Timing boundaries
%   -----------------
%   Each enabled benchmark uses timeit and reports seconds. Selection timing
%   repeats the full grid, CV, and final-stage Bayesian search on training data
%   only. This includes model fits needed by those searches, including the
%   final model that fitrgp returns after Bayesian optimization. Final plain
%   fits without remaining hyperparameter search are excluded from that timer.
%   Selection benchmarks suppress plots and verbose output. They can take much
%   longer than one selection run; timeit reports a median, not its elapsed time.
%   The models returned to the caller come from the original selection run.
%
%   FinalTrainingTime_s benchmarks three sequential fixed-parameter refits,
%   excluding CV, Bayesian optimization, and prediction. A selected Sigma is
%   held constant, while normal parameter estimation by FitMethod is retained.
%   For FitMethod='none', this stage only constructs the model. If KernelScale
%   was optimized, an enabled training benchmark returns NaN plus a warning
%   and status: public fitrgp arguments cannot reproduce its internally fixed
%   kernel-scale fit. Positioning results remain available in this case.
%
%   Test timing calls timeit separately for each test row. Each vector entry is
%   that row's median prediction time; the vector is a distribution over test
%   samples, not the raw repeated executions inside timeit. All three timings
%   are independent; selection timing never invokes another timing benchmark.
%
%   Dependencies
%   ------------
%   Statistics and Machine Learning Toolbox and Parallel Computing Toolbox.
%   External helpers: validateXyzInputs, getfieldwithdefault, createKFoldGroups,
%   makeBayesoptOptions, estimatePositionUsingXyzMachineLearningBasedModels,
%   computePositioningError, normalizeOptimizerTimingOptions,
%   benchmarkOptimizerStage, and evaluateOptimizerTestSamples.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    try
        %% Initialization and independent timing options
        % ==========================================================================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest);
        flags = normalizeOptimizerTimingOptions(optimizationOptions);
        opt = normalizeGprOptions(optimizationOptions, size(inputTraining, 1));
        opt.measureHyperparameterSelectionTime = flags.measureHyperparameterSelectionTime;
        opt.measureFinalTrainingTime = flags.measureFinalTrainingTime;
        opt.measureTestTime = flags.measureTestTime;
        opt.measureComputationalTime = flags.measureTestTime;

        %% Actual selection and selected final models
        % ==========================================================================================
        selected = selectGprConfiguration(inputTraining, outputTraining, opt, false);
        allResults = selected.allResults;
        bestParameters = selected.bestParameters;
        resultsStructure = selected.resultsStructure;
        bestX = selected.bestModels.xModel;
        bestY = selected.bestModels.yModel;
        bestZ = selected.bestModels.zModel;
        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        timing = struct( ...
            'HyperparameterSelectionTime_s', NaN, ...
            'FinalTrainingTime_s', NaN, ...
            'TestSampleTimes_s', nan(size(inputTest, 1), 1), ...
            'MeanTime_s', NaN, ...
            'StdTime_s', NaN, ...
            'FinalTrainingTimeStatus', "disabled");

        %% Optional selection and final training benchmarks
        % ==========================================================================================
        if flags.measureHyperparameterSelectionTime
            benchmarkOptions = opt;
            benchmarkOptions.showPlots = false;
            benchmarkOptions.verbose = 0;
            benchmarkOptions.showLog = false;
            selectionFcn = @() selectGprConfiguration( ...
                inputTraining, outputTraining, benchmarkOptions, true);
            timing.HyperparameterSelectionTime_s = benchmarkOptimizerStage(selectionFcn, 1);
        end

        if flags.measureFinalTrainingTime
            [timing.FinalTrainingTime_s, timing.FinalTrainingTimeStatus] = ...
                measureFinalTrainingTime(inputTraining, outputTraining, ...
                bestX, bestY, bestZ, opt, selected.finalSeedOffset);
        end

        %% Test predictions and their timing distribution
        % ==========================================================================================
        [testEstimations, timing.TestSampleTimes_s] = evaluateOptimizerTestSamples( ...
            bestModel, inputTest, flags.measureTestTime);
        timing.MeanTime_s = mean(timing.TestSampleTimes_s, 'omitnan');
        timing.StdTime_s = std(timing.TestSampleTimes_s, 'omitnan');

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';
        if numel(testSummary) ~= selected.nSummaryColumns
            error(['Final computePositioningError(...).summary has %d columns, ', ...
                'but the results table expects %d.'], ...
                numel(testSummary), selected.nSummaryColumns);
        end

        bestResult = array2table( ...
            [testSummary, timing.MeanTime_s, timing.StdTime_s], ...
            'VariableNames', selected.resultFields);
        bestResult.HyperparameterSelectionTime_s = timing.HyperparameterSelectionTime_s;
        bestResult.FinalTrainingTime_s = timing.FinalTrainingTime_s;

        resultsStructure.finalComputationalTimes_s = timing.TestSampleTimes_s;
        resultsStructure.hyperparameterSelectionTime_s = timing.HyperparameterSelectionTime_s;
        resultsStructure.finalTrainingTime_s = timing.FinalTrainingTime_s;
        resultsStructure.finalTrainingTimeStatus = timing.FinalTrainingTimeStatus;
        resultsStructure.timing = timing;

    catch ME
        disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end
end


%% Local functions
% ==================================================================================================

function selected = selectGprConfiguration( ...
        inputTraining, outputTraining, opt, selectionTimingOnly)
%SELECTGPRCONFIGURATION Select grid and remaining GPR parameters using training data.
%
%   No timing function or test-data evaluation is called from this stage.
%   selectionTimingOnly skips final ordinary fits that select no parameters.
%   It retains final Bayesian searches and all fits needed by cross-validation.
%   The normal call also obtains each final model for prediction.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    nTrainingSamples = size(inputTraining, 1);
    defs = getConstants();

    %% Hyperparameter grid
    % ==========================================================================================
    if opt.completeSearch
        basisFunctionList  = defs.basisFunction.completeRange;
        kernelFunctionList = defs.kernelFunction.completeRange;
        standardizeList    = defs.standardize.completeRange;
        fitMethodList      = defs.fitMethod.completeRange;
        predictMethodList  = defs.predictMethod.completeRange;
    else
        basisFunctionList  = defs.basisFunction.reducedRange;
        kernelFunctionList = defs.kernelFunction.reducedRange;
        standardizeList    = defs.standardize.reducedRange;
        fitMethodList      = defs.fitMethod.reducedRange;
        predictMethodList  = defs.predictMethod.reducedRange;
    end

    basisFunctionList  = string(basisFunctionList(:));
    kernelFunctionList = string(kernelFunctionList(:));
    standardizeList    = logical(standardizeList(:));
    fitMethodList      = string(fitMethodList(:));
    predictMethodList  = string(predictMethodList(:));

    if isempty(basisFunctionList) || isempty(kernelFunctionList) || ...
            isempty(standardizeList) || ...
            isempty(fitMethodList) || isempty(predictMethodList)
        error('At least one GPR hyperparameter list is empty.');
    end

    %% One-coordinate configurations
    % ==========================================================================================
    nBasis   = numel(basisFunctionList);
    nKernel  = numel(kernelFunctionList);
    nStd     = numel(standardizeList);
    nFit     = numel(fitMethodList);
    nPredict = numel(predictMethodList);

    [basisIdx, kernelIdx, stdIdx, fitIdx, predictIdx] = ndgrid( ...
        1:nBasis, 1:nKernel, 1:nStd, 1:nFit, 1:nPredict);

    coordBasisVec   = basisFunctionList(basisIdx(:));
    coordKernelVec  = kernelFunctionList(kernelIdx(:));
    coordStdVec     = standardizeList(stdIdx(:));
    coordFitVec     = fitMethodList(fitIdx(:));
    coordPredictVec = predictMethodList(predictIdx(:));

    nCoordComb = numel(coordBasisVec);

    %% XYZ configuration expansion
    % ==========================================================================================
    if opt.allowXYZvariability

        nCombRequested = nCoordComb^3;

        if nCombRequested > opt.maxCombinations
            error(['The requested GPR grid has %.0f combinations. ', ...
                'Reduce the search space, set allowXYZvariability=false, ', ...
                'or increase optimizationOptions.maxCombinations.'], nCombRequested);
        end

        [xConfigIdx, yConfigIdx, zConfigIdx] = ndgrid( ...
            1:nCoordComb, 1:nCoordComb, 1:nCoordComb);

        xConfigIdx = xConfigIdx(:);
        yConfigIdx = yConfigIdx(:);
        zConfigIdx = zConfigIdx(:);

    else

        xConfigIdx = (1:nCoordComb).';
        yConfigIdx = xConfigIdx;
        zConfigIdx = xConfigIdx;
    end

    basisVecX = coordBasisVec(xConfigIdx);
    basisVecY = coordBasisVec(yConfigIdx);
    basisVecZ = coordBasisVec(zConfigIdx);

    kernelVecX = coordKernelVec(xConfigIdx);
    kernelVecY = coordKernelVec(yConfigIdx);
    kernelVecZ = coordKernelVec(zConfigIdx);

    standardizeVecX = coordStdVec(xConfigIdx);
    standardizeVecY = coordStdVec(yConfigIdx);
    standardizeVecZ = coordStdVec(zConfigIdx);

    fitMethodVecX = coordFitVec(xConfigIdx);
    fitMethodVecY = coordFitVec(yConfigIdx);
    fitMethodVecZ = coordFitVec(zConfigIdx);

    predictMethodVecX = coordPredictVec(xConfigIdx);
    predictMethodVecY = coordPredictVec(yConfigIdx);
    predictMethodVecZ = coordPredictVec(zConfigIdx);

    nComb = numel(basisVecX);

    allResultFields = defs.allResultsTableFields;
    if isstring(allResultFields)
        allResultFields = cellstr(allResultFields);
    end

    nHyperparameterColumns = 15;
    nTimingColumns         = 2;
    nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns - nTimingColumns;

    if nSummaryColumns <= 0
        error('Invalid GPR results table schema.');
    end

    resultFields = allResultFields(nHyperparameterColumns + 1:end);

    %% K-fold generation over training data
    % ==========================================================================================
    foldId = createKFoldGroups(nTrainingSamples, opt.kFolds, opt.rngSeed);

    %% Parallel cross-validation
    % ==========================================================================================
    ITConst   = parallel.pool.Constant(inputTraining);
    OTConst   = parallel.pool.Constant(outputTraining);
    foldConst = parallel.pool.Constant(foldId);
    optConst  = parallel.pool.Constant(opt);

    rowsMetrics = cell(nComb, 1);
    rowsStatus  = cell(nComb, 1);

    parfor idx = 1:nComb

        inputTraining_i  = ITConst.Value;
        outputTraining_i = OTConst.Value;
        foldId_i         = foldConst.Value;
        opt_i            = optConst.Value;

        basisX = basisVecX(idx);
        basisY = basisVecY(idx);
        basisZ = basisVecZ(idx);

        kernelX = kernelVecX(idx);
        kernelY = kernelVecY(idx);
        kernelZ = kernelVecZ(idx);

        standardizeX = standardizeVecX(idx);
        standardizeY = standardizeVecY(idx);
        standardizeZ = standardizeVecZ(idx);

        fitMethodX = fitMethodVecX(idx);
        fitMethodY = fitMethodVecY(idx);
        fitMethodZ = fitMethodVecZ(idx);

        predictMethodX = predictMethodVecX(idx);
        predictMethodY = predictMethodVecY(idx);
        predictMethodZ = predictMethodVecZ(idx);

        try

            foldSummaries = nan(opt_i.kFolds, nSummaryColumns);

            % -- Cross-validation over training data ------------------------------------------
            for foldIdx = 1:opt_i.kFolds

                validationMask = (foldId_i == foldIdx);
                trainingMask   = ~validationMask;

                inputFoldTraining  = inputTraining_i(trainingMask, :);
                outputFoldTraining = outputTraining_i(trainingMask, :);

                inputValidation    = inputTraining_i(validationMask, :);
                outputValidation   = outputTraining_i(validationMask, :);

                seedOffset = 1000000 + idx * 1000 + foldIdx * 10;

                [xModel, yModel, zModel] = trainXyzFitrgpModels( ...
                    inputFoldTraining, outputFoldTraining, ...
                    basisX, basisY, basisZ, ...
                    kernelX, kernelY, kernelZ, ...
                    standardizeX, standardizeY, standardizeZ, ...
                    fitMethodX, fitMethodY, fitMethodZ, ...
                    predictMethodX, predictMethodY, predictMethodZ, ...
                    opt_i, false, seedOffset);

                estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
                    xModel, yModel, zModel, inputValidation);

                errStats = computePositioningError(estimations, outputValidation);
                currentSummary = errStats.summary(:).';

                if numel(currentSummary) ~= nSummaryColumns
                    error(['computePositioningError(...).summary has %d columns, ', ...
                        'but the results table expects %d.'], ...
                        numel(currentSummary), nSummaryColumns);
                end

                foldSummaries(foldIdx, :) = currentSummary;
            end

            cvSummary = mean(foldSummaries, 1, 'omitnan');

            % Timing is intentionally not measured during CV.
            rowsMetrics{idx} = [cvSummary, nan, nan];
            rowsStatus{idx}  = "ok";

        catch comboError

            rowsMetrics{idx} = nan(1, nSummaryColumns + nTimingColumns);
            rowsStatus{idx}  = string(comboError.message);
        end
    end

    %% Results table from cross-validation
    % ==========================================================================================
    cvMetricsMat = cell2mat(rowsMetrics);

    hyperparameterTable = table( ...
        basisVecX, kernelVecX, standardizeVecX, fitMethodVecX, predictMethodVecX, ...
        basisVecY, kernelVecY, standardizeVecY, fitMethodVecY, predictMethodVecY, ...
        basisVecZ, kernelVecZ, standardizeVecZ, fitMethodVecZ, predictMethodVecZ, ...
        'VariableNames', allResultFields(1:nHyperparameterColumns));

    metricTable = array2table(cvMetricsMat, 'VariableNames', resultFields);
    allResults  = [hyperparameterTable, metricTable];

    if ~ismember('Mean_m', allResults.Properties.VariableNames)
        error('The GPR CV results table must contain a variable named Mean_m.');
    end

    %% Best hyperparameters from CV
    % ==========================================================================================
    meanErrors = allResults.Mean_m;
    validCandidates = find(~isnan(meanErrors));

    if isempty(validCandidates)
        error('No valid CV result was found. All Mean_m values are NaN.');
    end

    [~, localBestIdx] = min(meanErrors(validCandidates));
    bestIdx = validCandidates(localBestIdx);

    bestParameters = allResults(bestIdx, 1:nHyperparameterColumns);

    %% Final-stage remaining-parameter selection and returned models
    % ==============================================================================================
    finalSeedOffset = 2000000 + bestIdx * 1000;
    axisArguments = { ...
        {basisVecX(bestIdx), kernelVecX(bestIdx), standardizeVecX(bestIdx), ...
            fitMethodVecX(bestIdx), predictMethodVecX(bestIdx)}, ...
        {basisVecY(bestIdx), kernelVecY(bestIdx), standardizeVecY(bestIdx), ...
            fitMethodVecY(bestIdx), predictMethodVecY(bestIdx)}, ...
        {basisVecZ(bestIdx), kernelVecZ(bestIdx), standardizeVecZ(bestIdx), ...
            fitMethodVecZ(bestIdx), predictMethodVecZ(bestIdx)}};
    bestModels = cell(1, 3);

    for axisIdx = 1:3
        args = axisArguments{axisIdx};
        hpoList = getCompatibleGprHpoList(opt.gprOptimizeHyperparameters, args{2});
        hasRemainingSearch = opt.optimizeRemainingHyperparameters && ...
            ~isempty(hpoList) && nTrainingSamples >= 2;

        if selectionTimingOnly && ~hasRemainingSearch
            continue;
        end

        bestModels{axisIdx} = trainOneFitrgpModel( ...
            inputTraining, outputTraining(:, axisIdx), args{:}, ...
            opt, true, finalSeedOffset + axisIdx);
    end

    %% Selection outputs and metadata
    % ==============================================================================================
    resultsStructure = struct();
    resultsStructure.catalog.basisFunction = basisFunctionList;
    resultsStructure.catalog.kernelFunction = kernelFunctionList;
    resultsStructure.catalog.standardize = standardizeList;
    resultsStructure.catalog.fitMethod = fitMethodList;
    resultsStructure.catalog.predictMethod = predictMethodList;
    resultsStructure.headers = allResultFields;
    resultsStructure.optionsUsed = opt;
    resultsStructure.cvFoldId = foldId;
    resultsStructure.comboStatus = vertcat(rowsStatus{:});
    resultsStructure.selectedCvIndex = bestIdx;
    resultsStructure.selectedCvRow = allResults(bestIdx, :);
    resultsStructure.bestModels = struct( ...
        'xModel', bestModels{1}, 'yModel', bestModels{2}, 'zModel', bestModels{3});

    selected = struct();
    selected.allResults = allResults;
    selected.bestParameters = bestParameters;
    selected.bestModels = resultsStructure.bestModels;
    selected.finalSeedOffset = finalSeedOffset;
    selected.resultFields = resultFields;
    selected.nSummaryColumns = nSummaryColumns;
    selected.resultsStructure = resultsStructure;
end


function opt = normalizeGprOptions(optimizationOptions, nTrainingSamples)
%NORMALIZEGPROPTIONS Apply defaults and validate cross-validation/search options.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    opt = struct();

    opt.completeSearch = getfieldwithdefault(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault( ...
        optimizationOptions, 'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault( ...
        optimizationOptions, 'measureComputationalTime', false);
    opt.showLog = getfieldwithdefault(optimizationOptions, 'showLog', false);

    if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
        opt.kFolds = optimizationOptions.kFolds;
    elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
        opt.kFolds = optimizationOptions.kFold;
    else
        opt.kFolds = 5;
    end

    validateattributes(opt.kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.kFolds');
    opt.kFolds = min(opt.kFolds, nTrainingSamples);

    if isfield(optimizationOptions, 'bayesoptKFolds') && ...
            ~isempty(optimizationOptions.bayesoptKFolds)
        opt.bayesoptKFolds = optimizationOptions.bayesoptKFolds;
    elseif isfield(optimizationOptions, 'kfold') && ~isempty(optimizationOptions.kfold)
        opt.bayesoptKFolds = optimizationOptions.kfold;
    else
        opt.bayesoptKFolds = 5;
    end

    validateattributes(opt.bayesoptKFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.bayesoptKFolds');

    opt.acquisitionFunctionName = getfieldwithdefault(optimizationOptions, ...
        'acquisitionFunctionName', 'expected-improvement-plus');
    opt.verbose = getfieldwithdefault(optimizationOptions, 'verbose', 0);
    opt.showPlots = getfieldwithdefault(optimizationOptions, 'showPlots', false);
    opt.maxTime = getfieldwithdefault(optimizationOptions, 'maxTime', 5);
    opt.maxObjectiveEvaluations = getfieldwithdefault( ...
        optimizationOptions, 'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault(optimizationOptions, 'rngSeed', []);
    opt.maxCombinations = getfieldwithdefault(optimizationOptions, 'maxCombinations', 1e6);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    if isfield(optimizationOptions, 'gprOptimizeHyperparameters') && ...
            ~isempty(optimizationOptions.gprOptimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.gprOptimizeHyperparameters);
    elseif isfield(optimizationOptions, 'optimizeHyperparameters') && ...
            ~isempty(optimizationOptions.optimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.optimizeHyperparameters);
    else
        opt.gprOptimizeHyperparameters = "Sigma";
    end

    opt.gprOptimizeHyperparameters = opt.gprOptimizeHyperparameters(:).';
    validateGprHpoList(opt.gprOptimizeHyperparameters);
end


function [xModel, yModel, zModel] = trainXyzFitrgpModels( ...
    inputTraining, outputTraining, ...
    basisX, basisY, basisZ, ...
    kernelX, kernelY, kernelZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    fitMethodX, fitMethodY, fitMethodZ, ...
    predictMethodX, predictMethodY, predictMethodZ, ...
    opt, isFinalStage, seedOffset)
%TRAINXYZFITRGPMODELS Train the x, y, and z models sequentially.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    xModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 1), ...
        basisX, kernelX, standardizeX, fitMethodX, predictMethodX, ...
        opt, isFinalStage, seedOffset + 1);

    yModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 2), ...
        basisY, kernelY, standardizeY, fitMethodY, predictMethodY, ...
        opt, isFinalStage, seedOffset + 2);

    zModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 3), ...
        basisZ, kernelZ, standardizeZ, fitMethodZ, predictMethodZ, ...
        opt, isFinalStage, seedOffset + 3);
end


function model = trainOneFitrgpModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    basisFunction, kernelFunction, standardizeFlag, fitMethod, predictMethod, ...
    opt, isFinalStage, seedOffset)
%TRAINONEFITRGPMODEL Train one axis, with optional Bayesian optimization.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    if ~isempty(opt.rngSeed)
        rng(opt.rngSeed + seedOffset, 'twister');
    end

    commonArgs = { ...
        'BasisFunction', char(basisFunction), ...
        'KernelFunction', char(kernelFunction), ...
        'Standardize', logical(standardizeFlag), ...
        'FitMethod', char(fitMethod), ...
        'PredictMethod', char(predictMethod)};

    hpoList = getCompatibleGprHpoList(opt.gprOptimizeHyperparameters, kernelFunction);

    if opt.optimizeRemainingHyperparameters && ~isempty(hpoList) && size(inputTraining, 1) >= 2

        optBayes = makeBayesoptOptions(opt, size(inputTraining, 1), isFinalStage);

        model = fitrgp( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            commonArgs{:}, ...
            'OptimizeHyperparameters', cellstr(hpoList), ...
            'HyperparameterOptimizationOptions', optBayes);

    else

        model = fitrgp( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            commonArgs{:});
    end
end


function validateGprHpoList(hpoList)
%VALIDATEGPRHPOLIST Prevent optimization from overriding the outer-grid choices.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    hpoLower = lower(string(hpoList));

    if any(hpoLower == "all")
        error(['Do not use "all" for optimizationOptions.gprOptimizeHyperparameters here, ', ...
               'because it can override hyperparameters controlled by the outer grid.']);
    end

    forbidden = ["basisfunction", "kernelfunction", "standardize"];

    if any(ismember(hpoLower, forbidden))
        error(['Do not include BasisFunction, KernelFunction, or Standardize in ', ...
            'optimizationOptions.gprOptimizeHyperparameters ', ...
            'when they are selected by the outer grid.']);
    end
end


function hpoList = getCompatibleGprHpoList(hpoList, kernelFunction)
%GETCOMPATIBLEGPRHPOLIST Resolve aliases and omit unsupported ARD kernel-scale tuning.
%
%   Here, 'auto' means Sigma only because the outer grid controls Standardize.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    hpoList = string(hpoList);
    hpoList = hpoList(:).';
    hpoLower = lower(hpoList);

    if any(hpoLower == "auto")
        hpoList = "Sigma";
        hpoLower = lower(hpoList);
    end

    if any(hpoLower == "none")
        hpoList = string.empty(1, 0);
        return;
    end

    if startsWith(lower(string(kernelFunction)), "ard")
        hpoList(hpoLower == "kernelscale") = [];
    end
end


function defs = getConstants()
%GETCONSTANTS Define only the constants used by this GPR optimizer.
%
%   Returns the complete/reduced search ranges and ordered results-table
%   column names. No external getConstants.m file is required.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    % -- Results table -----------------------------------------------------------------------------
    defs.allResultsTableFields = { ...
        'X_BasisFunction', 'X_KernelFunction', 'X_Standardize', ...
        'X_FitMethod', 'X_PredictMethod', ...
        'Y_BasisFunction', 'Y_KernelFunction', 'Y_Standardize', ...
        'Y_FitMethod', 'Y_PredictMethod', ...
        'Z_BasisFunction', 'Z_KernelFunction', 'Z_Standardize', ...
        'Z_FitMethod', 'Z_PredictMethod', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    % -- Complete search space ---------------------------------------------------------------------
    defs.basisFunction.completeRange = ["none", "constant", "linear", "pureQuadratic"];
    defs.kernelFunction.completeRange = [ ...
        "squaredexponential", "matern32", "matern52", "exponential", ...
        "rationalquadratic", "ardmatern32", "ardmatern52", "ardsquaredexponential"];
    defs.standardize.completeRange = [true, false];
    defs.fitMethod.completeRange = ["none", "exact", "sd", "sr", "fic"];
    defs.predictMethod.completeRange = ["exact", "bcd", "sd", "sr", "fic"];

    % -- Reduced search space ----------------------------------------------------------------------
    defs.basisFunction.reducedRange = ["none", "constant", "linear"];
    defs.kernelFunction.reducedRange = "squaredexponential";
    defs.standardize.reducedRange = true;
    defs.fitMethod.reducedRange = "exact";
    defs.predictMethod.reducedRange = "exact";
end


function [trainingTime_s, status] = measureFinalTrainingTime( ...
        trainX, trainY, xModel, yModel, zModel, opt, seedOffset)
%MEASUREFINALTRAININGTIME Benchmark fitting with the selected GPR hyperparameters.
%
%   Keep Bayesian optimization and parameter extraction outside timeit.
%   Restore the random number generator state after the benchmark. If an
%   axis optimized KernelScale, return NaN rather than time a different fit.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    selectedModels = {xModel, yModel, zModel};
    fitArguments = cell(1, 3);

    for axisIdx = 1:3
        [fitArguments{axisIdx}, hasFixedKernelScale] = ...
            getFinalGprFitArguments(selectedModels{axisIdx});

        if hasFixedKernelScale
            trainingTime_s = NaN;
            status = "not measured: KernelScale was optimized; a matching fixed-scale " + ...
                "refit is not exposed by the public fitrgp API";
            warning('optimizeGaussianProcessFingerprintingPositioning:TrainingTimeUnavailable', ...
                '%s. Final models and positioning results are retained.', char(status));
            return;
        end
    end

    trainFcn = @() trainFinalGprModels(trainX, trainY, fitArguments, opt.rngSeed, seedOffset);
    trainingTime_s = benchmarkOptimizerStage(trainFcn, 1);
    status = "measured: median of three sequential fixed-hyperparameter fits";
end


function [args, hasFixedKernelScale] = getFinalGprFitArguments(model)
%GETFINALGPRFITARGUMENTS Prepare an equivalent fit without repeating Bayesian search.
%
%   Preserve the chosen fitting method and default parameter initialization.
%   An optimized Sigma is fixed as in fitrgp's Bayesian-optimization fit.
%   A compatible lower bound prevents fitrgp from raising this selected Sigma.
%   Other kernel parameters are still estimated by the selected FitMethod.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    args = { ...
        'BasisFunction', model.BasisFunction, ...
        'KernelFunction', model.KernelFunction, ...
        'Standardize', ~isempty(model.PredictorLocation), ...
        'FitMethod', model.FitMethod, ...
        'PredictMethod', model.PredictMethod};
    hasFixedKernelScale = false;

    if isempty(model.HyperparameterOptimizationResults)
        return;
    end

    selectedPoint = bestPoint(model.HyperparameterOptimizationResults);
    selectedNames = string(selectedPoint.Properties.VariableNames);
    hasFixedKernelScale = any(strcmpi(selectedNames, 'KernelScale'));

    if any(strcmpi(selectedNames, 'Sigma'))
        % Use the fitted value, which is held constant in the selected model.
        % The Sigma search has a lower limit of 1e-4, above the 1e-6 tolerance.
        args = [args, {'Sigma', model.Sigma, 'ConstantSigma', true, ...
            'SigmaLowerBound', model.Sigma / 2}];
    end
end


function models = trainFinalGprModels(trainX, trainY, fitArguments, rngSeed, seedOffset)
%TRAINFINALGPRMODELS Refit all three axes without hyperparameter search or CV.
%
%   Normal parameter estimation remains enabled by each axis's FitMethod.
%   Use the same per-axis seed convention as the original final training.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    axisNames = {'xModel', 'yModel', 'zModel'};
    models = struct('xModel', [], 'yModel', [], 'zModel', []);

    for axisIdx = 1:3
        if ~isempty(rngSeed)
            rng(rngSeed + seedOffset + axisIdx, 'twister');
        end

        args = fitArguments{axisIdx};
        models.(axisNames{axisIdx}) = fitrgp(trainX, trainY(:, axisIdx), args{:});
    end
end

function optBayes = makeBayesoptOptions(opt, nSamples, isFinalStage)
%MAKEBAYESOPTOPTIONS Build shared Bayesian-optimization options for XYZ models.
%
%   optBayes = makeBayesoptOptions(opt, nSamples, isFinalStage)
%
%   Uses opt.maxTime for MaxTime. Final training applies
%   opt.finalTrainingTimeMultiplier and enables the configured plotting and
%   parallel flags. A CVPartition is included when the inner fold count is
%   at least two. Other fields are copied from the normalized opt structure.
%
%   Shared by the GPR and neural-network optimizers. Both supply a normalized
%   options structure containing all fields read below. The legacy NN
%   trainingTime option does not control this maxTime-based helper.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    innerKFolds = min(opt.bayesoptKFolds, nSamples);

    timeMultiplier = 1;
    if isFinalStage
        timeMultiplier = opt.finalTrainingTimeMultiplier;
    end

    optBayes = struct();
    optBayes.Optimizer = 'bayesopt';
    optBayes.AcquisitionFunctionName = char(opt.acquisitionFunctionName);
    optBayes.Verbose = opt.verbose;
    optBayes.ShowPlots = logical(opt.showPlots) && logical(isFinalStage);
    optBayes.MaxTime = opt.maxTime * timeMultiplier;
    optBayes.UseParallel = logical(opt.useParallel) && logical(isFinalStage);

    if ~isempty(opt.maxObjectiveEvaluations)
        optBayes.MaxObjectiveEvaluations = opt.maxObjectiveEvaluations * timeMultiplier;
    end

    if innerKFolds >= 2
        optBayes.CVPartition = cvpartition(nSamples, 'KFold', innerKFolds);
    end
end
