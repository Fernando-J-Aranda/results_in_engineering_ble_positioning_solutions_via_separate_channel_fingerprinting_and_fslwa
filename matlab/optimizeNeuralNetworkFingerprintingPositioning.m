function [allResults, bestResult, bestModel, bestParameters, ...
        bestErrorDistribution, resultsStructure, timing] = ...
        optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, ...
        outputTraining, outputTest, optimizationOptions)
%OPTIMIZENEURALNETWORKFINGERPRINTINGPOSITIONING Optimize neural-network positioning.
%
%   [allResults, bestResult, bestModel, bestParameters, ...
%       bestErrorDistribution, resultsStructure, timing] = ...
%       optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, ...
%       outputTraining, outputTest, optimizationOptions)
%
%   Select activation functions and standardization using training-only k-fold
%   cross-validation. Resolve remaining hyperparameters on the complete training
%   data, then evaluate the selected models on the independent test set.
%
%   Inputs
%   ------
%   inputTraining  : Ntrain-by-D numeric predictor matrix.
%   inputTest      : Ntest-by-D numeric predictor matrix.
%   outputTraining : Ntrain-by-3 coordinates [x y z], in meters.
%   outputTest     : Ntest-by-3 coordinates [x y z], in meters.
%   optimizationOptions : Optional structure. Timing flags, all false by default:
%       measureHyperparameterSelectionTime : Benchmark the complete selection phase.
%       measureFinalTrainingTime           : Benchmark three final fixed-parameter fits.
%       measureTestTime                    : Benchmark each test sample separately.
%   The legacy measureComputationalTime flag supplies measureTestTime only when
%   measureTestTime is omitted or empty. Disabled measurements contain NaN.
%
%   Other principal options and defaults:
%       completeSearch                   [false]
%       allowXYZvariability              [false]
%       kFolds                           [5]     Outer cross-validation folds.
%       bayesoptKFolds                   [5]     Inner optimization folds.
%       optimizeRemainingHyperparameters [true]
%       nnetOptimizeHyperparameters      ["Lambda", "LayerSizes"]
%       acquisitionFunctionName          ['expected-improvement-plus']
%       maxObjectiveEvaluations          []      Use MATLAB's default budget.
%       useParallel                      [false] Final Bayesian optimization.
%       rngSeed                          []      Do not reset the random stream.
%       showPlots                        [false]
%       verbose                          [0]
%   Original Bayesian-optimization limits remain 5 seconds per axis during CV
%   and four times that limit during final-stage hyperparameter selection.
%   The legacy trainingTime option remains recorded but does not set this limit.
%
%   Outputs
%   -------
%   The original first six outputs retain their order and meaning:
%   allResults : CV table with six grid columns, five error columns, and two
%       inference-time columns (NaN during CV).
%   bestResult : Test-error metrics, MeanTime_s, StdTime_s,
%       HyperparameterSelectionTime_s, and FinalTrainingTime_s.
%   bestModel : Function handle returning N-by-3 predictions for N query rows.
%   bestParameters : One-row table containing the selected six grid parameters.
%   bestErrorDistribution : Output from computePositioningError on the test set.
%   resultsStructure : Options, CV details, selected models, layer sizes,
%       fixed training parameters, and timing. Existing timing fields are retained.
%   timing : Structure with fields HyperparameterSelectionTime_s,
%       FinalTrainingTime_s, TestSampleTimes_s, MeanTime_s, StdTime_s, and
%       FinalTrainingTimeStatus. TestSampleTimes_s is Ntest-by-1, in test-row order.
%
%   Timing definitions
%   ------------------
%   Selection timing repeats the outer grid/CV search and any final-stage
%   Bayesian optimization. The fits that fitrnet necessarily returns during
%   Bayesian optimization belong to this selection workload. Plain final fits
%   are excluded when final-stage hyperparameter optimization is disabled.
%   Final training timing repeats three fresh fits using the selected network
%   architectures, regularization, standardization, activations, and initializers.
%   It excludes hyperparameter search, CV, and prediction.
%   Test timing uses timeit on one test row at a time. MeanTime_s and StdTime_s
%   summarize these per-sample median durations; TestSampleTimes_s is their
%   distribution across samples, not the internal repetitions of timeit.
%   All reported times are seconds. Enabled benchmarks repeat work; they are
%   not additive wall-clock measurements of one optimizer run. Temporary models
%   are discarded, selected models are retained, and benchmark RNG state is restored.
%   Selection timing suppresses optimizer plots and verbose logging.
%
%   Dependencies
%   ------------
%   Statistics and Machine Learning Toolbox and Parallel Computing Toolbox.
%   Shared helpers: normalizeOptimizerTimingOptions, benchmarkOptimizerStage,
%   evaluateOptimizerTestSamples, validateXyzInputs, getfieldwithdefault,
%   createKFoldGroups, makeBayesoptOptions,
%   estimatePositionUsingXyzMachineLearningBasedModels, and computePositioningError.
%   Optional error reporter: showErrorMessage. computePositioningError.summary
%   must contain [Pct50_m, Pct90_m, Pct99_m, Mean_m, Std_m].
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    try
        %% Options and actual hyperparameter selection
        % ==========================================================================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest);
        opt = normalizeNeuralNetworkOptions(optimizationOptions, size(inputTraining, 1));
        flags = normalizeOptimizerTimingOptions(optimizationOptions);
        opt.measureHyperparameterSelectionTime = flags.measureHyperparameterSelectionTime;
        opt.measureFinalTrainingTime = flags.measureFinalTrainingTime;
        opt.measureTestTime = flags.measureTestTime;
        opt.measureComputationalTime = flags.measureTestTime;

        selected = selectNeuralNetworkConfiguration(inputTraining, outputTraining, opt);
        allResults = selected.allResults;
        bestParameters = selected.bestParameters;

        % Final Bayesian selection already returns fitted models. When it is
        % disabled, perform the original plain final fits outside selection.
        finalModels = selected.models;
        if isempty(finalModels)
            finalModels = trainSelectedNeuralNetworkModels( ...
                inputTraining, outputTraining, selected, opt);
        end
        bestX = finalModels{1};
        bestY = finalModels{2};
        bestZ = finalModels{3};
        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        timing = struct( ...
            'HyperparameterSelectionTime_s', NaN, ...
            'FinalTrainingTime_s', NaN, ...
            'TestSampleTimes_s', nan(size(inputTest, 1), 1), ...
            'MeanTime_s', NaN, ...
            'StdTime_s', NaN, ...
            'FinalTrainingTimeStatus', "disabled");

        %% Optional hyperparameter-selection benchmark
        % ==========================================================================================
        if flags.measureHyperparameterSelectionTime
            benchmarkOptions = opt;
            benchmarkOptions.showPlots = false;
            benchmarkOptions.verbose = 0;
            selectionFcn = @() selectNeuralNetworkConfiguration( ...
                inputTraining, outputTraining, benchmarkOptions);
            timing.HyperparameterSelectionTime_s = benchmarkOptimizerStage(selectionFcn, 1);
        end

        %% Optional final-training benchmark
        % ==========================================================================================
        finalParameters = getFinalNeuralNetworkParameters(finalModels, selected.standardize);
        if flags.measureFinalTrainingTime
            trainFcn = @() trainFixedNeuralNetworkModels( ...
                inputTraining, outputTraining, finalParameters, ...
                opt.rngSeed, selected.finalSeedOffset);
            timing.FinalTrainingTime_s = benchmarkOptimizerStage(trainFcn, 1);
            timing.FinalTrainingTimeStatus = "measured";
        end

        %% Final test evaluation and per-sample timing
        % ==========================================================================================
        [testEstimations, computationalTimes] = evaluateOptimizerTestSamples( ...
            bestModel, inputTest, flags.measureTestTime);
        timing.TestSampleTimes_s = computationalTimes;
        timing.MeanTime_s = mean(computationalTimes, 'omitnan');
        timing.StdTime_s = std(computationalTimes, 'omitnan');

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';
        if numel(testSummary) ~= selected.nSummaryColumns
            error(['Final computePositioningError(...).summary has %d columns, ' ...
                'but the results table expects %d.'], ...
                numel(testSummary), selected.nSummaryColumns);
        end

        bestResult = array2table( ...
            [testSummary, timing.MeanTime_s, timing.StdTime_s], ...
            'VariableNames', selected.resultFields);
        bestResult.HyperparameterSelectionTime_s = timing.HyperparameterSelectionTime_s;
        bestResult.FinalTrainingTime_s = timing.FinalTrainingTime_s;

        %% Results structure
        % ==========================================================================================
        resultsStructure = selected.resultsStructure;
        resultsStructure.bestModels = struct('xModel', bestX, 'yModel', bestY, 'zModel', bestZ);
        resultsStructure.finalComputationalTimes_s = computationalTimes;
        resultsStructure.layerSizesLog = makeLayerSizesLog(bestX, bestY, bestZ);
        resultsStructure.FinalTrainingTime_s = timing.FinalTrainingTime_s;
        resultsStructure.finalTrainingParameters = finalParameters;
        resultsStructure.timing = timing;

    catch ERROR
        if exist('showErrorMessage', 'file') == 2
            showErrorMessage(ERROR);
        else
            warning('%s', getReport(ERROR, 'extended', 'hyperlinks', 'off'));
        end
        rethrow(ERROR);
    end
end


%% Local functions
% ==================================================================================================

function selected = selectNeuralNetworkConfiguration(inputTraining, outputTraining, opt)
%SELECTNEURALNETWORKCONFIGURATION Run training-only CV and remaining parameter search.
%
%   This function contains no timing calls and never reads the independent
%   test set. It can be benchmarked without nesting timeit. When enabled,
%   final-stage Bayesian optimization resolves the remaining hyperparameters
%   and returns the original fitted models. Otherwise, plain final fitting
%   is deferred to the caller and excluded from selection timing.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    nTrainingSamples = size(inputTraining, 1);
    defs = getConstants();

    %% Hyperparameter grid
    % ==========================================================================================
    if opt.completeSearch
        activationFunctionList = defs.activationFunction.completeRange;
        standardizeList        = defs.standardize.completeRange;
    else
        activationFunctionList = defs.activationFunction.reducedRange;
        standardizeList        = defs.standardize.reducedRange;
    end

    activationFunctionList = string(activationFunctionList(:));
    standardizeList        = logical(standardizeList(:));

    if isempty(activationFunctionList)
        error('The neural-network activation-function list is empty.');
    end

    if isempty(standardizeList)
        error('The neural-network standardize list is empty.');
    end

    nAct = numel(activationFunctionList);
    nStd = numel(standardizeList);

    if opt.allowXYZvariability

        [actIdxX, actIdxY, actIdxZ, stdIdxX, stdIdxY, stdIdxZ] = ndgrid( ...
            1:nAct, 1:nAct, 1:nAct, 1:nStd, 1:nStd, 1:nStd);

        activationVecX = activationFunctionList(actIdxX(:));
        activationVecY = activationFunctionList(actIdxY(:));
        activationVecZ = activationFunctionList(actIdxZ(:));

        standardizeVecX = standardizeList(stdIdxX(:));
        standardizeVecY = standardizeList(stdIdxY(:));
        standardizeVecZ = standardizeList(stdIdxZ(:));

    else

        [actIdx, stdIdx] = ndgrid(1:nAct, 1:nStd);

        activationVecX = activationFunctionList(actIdx(:));
        activationVecY = activationVecX;
        activationVecZ = activationVecX;

        standardizeVecX = standardizeList(stdIdx(:));
        standardizeVecY = standardizeVecX;
        standardizeVecZ = standardizeVecX;
    end

    nComb = numel(activationVecX);

    allResultFields = defs.allResultsTableFields;
    if isstring(allResultFields)
        allResultFields = cellstr(allResultFields);
    end

    nHyperparameterColumns = 6;
    nTimingColumns         = 2;
    nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns - nTimingColumns;

    if nSummaryColumns <= 0
        error('Invalid neural-network results table schema.');
    end

    resultFields = allResultFields(nHyperparameterColumns + 1:end);

    %% K-fold generation over training data
    % ==========================================================================================
    foldId = createKFoldGroups(nTrainingSamples, opt.kFolds, opt.rngSeed);

    %% Cross-validation of candidate configurations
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

        activationX = activationVecX(idx);
        activationY = activationVecY(idx);
        activationZ = activationVecZ(idx);

        standardizeX = standardizeVecX(idx);
        standardizeY = standardizeVecY(idx);
        standardizeZ = standardizeVecZ(idx);

        try
            foldSummaries = nan(opt_i.kFolds, nSummaryColumns);

            % -- Cross-validation over training data -------------------------------------------
            for foldIdx = 1:opt_i.kFolds

                validationMask = (foldId_i == foldIdx);
                trainingMask   = ~validationMask;

                inputFoldTraining  = inputTraining_i(trainingMask, :);
                outputFoldTraining = outputTraining_i(trainingMask, :);

                inputValidation    = inputTraining_i(validationMask, :);
                outputValidation   = outputTraining_i(validationMask, :);

                seedOffset = 1000000 + idx * 1000 + foldIdx * 10;

                [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
                    inputFoldTraining, outputFoldTraining, ...
                    activationX, activationY, activationZ, ...
                    standardizeX, standardizeY, standardizeZ, ...
                    opt_i, false, seedOffset);

                estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
                    xModel, yModel, zModel, inputValidation);

                errStats = computePositioningError(estimations, outputValidation);
                currentSummary = errStats.summary(:).';

                if numel(currentSummary) ~= nSummaryColumns
                    error(['computePositioningError(...).summary has %d columns, ' ...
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
        activationVecX, standardizeVecX, ...
        activationVecY, standardizeVecY, ...
        activationVecZ, standardizeVecZ, ...
        'VariableNames', allResultFields(1:nHyperparameterColumns));

    metricTable = array2table(cvMetricsMat, 'VariableNames', resultFields);
    allResults  = [hyperparameterTable, metricTable];

    if ~ismember('Mean_m', allResults.Properties.VariableNames)
        error('The neural-network CV results table must contain a variable named Mean_m.');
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

    selected = struct();
    selected.allResults = allResults;
    selected.bestParameters = bestParameters;
    selected.activations = [activationVecX(bestIdx), ...
        activationVecY(bestIdx), activationVecZ(bestIdx)];
    selected.standardize = [standardizeVecX(bestIdx), ...
        standardizeVecY(bestIdx), standardizeVecZ(bestIdx)];
    selected.finalSeedOffset = 2000000 + bestIdx * 1000;
    selected.resultFields = resultFields;
    selected.nSummaryColumns = nSummaryColumns;
    selected.models = [];

    % -- Final-stage selection of architecture and remaining hyperparameters -----------------------
    hasFinalSearch = opt.optimizeRemainingHyperparameters && ...
        ~isempty(opt.nnetOptimizeHyperparameters) && nTrainingSamples >= 2 && ...
        ~all(strcmpi(opt.nnetOptimizeHyperparameters, "none"));
    if hasFinalSearch
        selected.models = trainSelectedNeuralNetworkModels( ...
            inputTraining, outputTraining, selected, opt);
    end

    resultsStructure = struct();
    resultsStructure.catalog.activations = activationFunctionList;
    resultsStructure.catalog.standardize = standardizeList;
    resultsStructure.headers = allResultFields;
    resultsStructure.optionsUsed = opt;
    resultsStructure.cvFoldId = foldId;
    resultsStructure.comboStatus = vertcat(rowsStatus{:});
    resultsStructure.selectedCvIndex = bestIdx;
    resultsStructure.selectedCvRow = allResults(bestIdx, :);
    selected.resultsStructure = resultsStructure;
end


function models = trainSelectedNeuralNetworkModels(inputTraining, outputTraining, selected, opt)
%TRAINSELECTEDNEURALNETWORKMODELS Apply the selected grid settings to the full training data.
%
%   Preserve the original final-stage training call and per-axis seed offsets.
%   Depending on opt, this either searches remaining hyperparameters or fits
%   the models directly with fitrnet defaults for those parameters.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    a = selected.activations;
    s = selected.standardize;
    [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
        inputTraining, outputTraining, a(1), a(2), a(3), s(1), s(2), s(3), ...
        opt, true, selected.finalSeedOffset);
    models = {xModel, yModel, zModel};
end


function opt = normalizeNeuralNetworkOptions(optimizationOptions, nTrainingSamples)
%NORMALIZENEURALNETWORKOPTIONS Normalize options and retain the original search budgets.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    opt = struct();

    opt.completeSearch = getfieldwithdefault(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault(optimizationOptions, ...
        'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault(optimizationOptions, ...
        'measureComputationalTime', false);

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
    opt.trainingTime = getfieldwithdefault(optimizationOptions, 'trainingTime', 60);
    opt.maxObjectiveEvaluations = getfieldwithdefault(optimizationOptions, ...
        'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault(optimizationOptions, 'rngSeed', []);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    opt.nnetOptimizeHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'nnetOptimizeHyperparameters', ["Lambda", "LayerSizes"]);
    opt.nnetOptimizeHyperparameters = string(opt.nnetOptimizeHyperparameters);
    opt.nnetOptimizeHyperparameters = opt.nnetOptimizeHyperparameters(:).';

    opt.maxTime = 5;

    validateNeuralNetworkHpoList(opt.nnetOptimizeHyperparameters);
end

function [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
    inputTraining, outputTraining, ...
    activationX, activationY, activationZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    opt, isFinalStage, seedOffset)
%TRAINXYZFITRNETMODELS Train the x, y, and z models sequentially.
%
%   Each axis can perform Bayesian optimization when enabled in opt.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    xModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 1), ...
        activationX, standardizeX, opt, isFinalStage, seedOffset + 1);

    yModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 2), ...
        activationY, standardizeY, opt, isFinalStage, seedOffset + 2);

    zModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 3), ...
        activationZ, standardizeZ, opt, isFinalStage, seedOffset + 3);
end

function model = trainOneFitrnetModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    activationFunction, standardizeFlag, opt, isFinalStage, seedOffset)
%TRAINONEFITRNETMODEL Train one coordinate model with optional Bayesian optimization.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if ~isempty(opt.rngSeed)
        rng(opt.rngSeed + seedOffset, 'twister');
    end

    if opt.optimizeRemainingHyperparameters && ...
            ~isempty(opt.nnetOptimizeHyperparameters) && size(inputTraining, 1) >= 2

        optBayes = makeBayesoptOptions(opt, size(inputTraining, 1), isFinalStage);

        model = fitrnet( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            'Activations', char(activationFunction), ...
            'Standardize', logical(standardizeFlag), ...
            'OptimizeHyperparameters', cellstr(opt.nnetOptimizeHyperparameters), ...
            'HyperparameterOptimizationOptions', optBayes);

    else

        model = fitrnet( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            'Activations', char(activationFunction), ...
            'Standardize', logical(standardizeFlag));
    end
end

function validateNeuralNetworkHpoList(hpoList)
%VALIDATENEURALNETWORKHPOLIST Keep grid-selected settings outside the inner search.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    selected = lower(string(hpoList));
    forbidden = ["activations", "standardize"];

    if any(ismember(selected, forbidden))
        error(['Do not include Activations or Standardize in ' ...
            'optimizationOptions.nnetOptimizeHyperparameters ' ...
            'when they are selected by the outer grid.']);
    end

    if any(selected == "auto")
        error(['Do not use optimizationOptions.nnetOptimizeHyperparameters="auto" here, ' ...
            'because it can override Activations and Standardize, ' ...
            'which are selected by the outer grid.']);
    end
end

function layerSizesLog = makeLayerSizesLog(xModel, yModel, zModel)
%MAKELAYERSIZESLOG Record the final network architecture for each coordinate.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    models = {xModel, yModel, zModel};
    coords = {'x', 'y', 'z'};

    layerSizesLog = repmat(struct('coord', '', 'layerSizes', []), 3, 1);

    for idx = 1:3
        layerSizesLog(idx).coord = coords{idx};

        if isprop(models{idx}, 'LayerSizes')
            layerSizesLog(idx).layerSizes = models{idx}.LayerSizes;
        else
            layerSizesLog(idx).layerSizes = [];
        end
    end
end

function defs = getConstants()
%GETCONSTANTS Define only the constants used by this neural-network optimizer.
%
%   Return the activation/standardization ranges and the ordered result-column
%   names. The supplied optimizer's schema is retained; unused metadata and
%   constants for other algorithms are omitted.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    %% Results table
    % ==============================================================================================
    defs.allResultsTableFields = { ...
        'xActivationFunction', 'xStandardize', ...
        'yActivationFunction', 'yStandardize', ...
        'zActivationFunction', 'zStandardize', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    %% Complete search space
    % ==============================================================================================
    defs.activationFunction.completeRange = ["relu", "tanh", "sigmoid", "none"];
    defs.standardize.completeRange = [true, false];

    %% Reduced search space
    % ==============================================================================================
    defs.activationFunction.reducedRange = ["relu", "tanh"];
    defs.standardize.reducedRange = true;
end

function parameters = getFinalNeuralNetworkParameters(models, standardizeFlags)
%GETFINALNEURALNETWORKPARAMETERS Extract the final fixed training configurations.
%
%   Use the fitted models rather than outer-grid values to preserve optimized
%   layer sizes, Lambda, and initialization methods. ModelParameters is a
%   parameter object; its properties are accessed using dot notation.
%   Standardization comes from Mu when available (MATLAB R2023b and later),
%   or from the selected outer-grid flag in earlier releases.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    parameters = cell(1, 3);

    for axisIdx = 1:3
        model = models{axisIdx};
        modelParameters = model.ModelParameters;

        p = struct();
        p.Activations = model.Activations;
        p.LayerSizes = model.LayerSizes;
        p.Lambda = modelParameters.Lambda;
        p.LayerWeightsInitializer = modelParameters.LayerWeightsInitializer;
        p.LayerBiasesInitializer = modelParameters.LayerBiasesInitializer;
        p.Standardize = logical(standardizeFlags(axisIdx));

        if isprop(model, 'Mu')
            p.Standardize = ~isempty(model.Mu);
        end

        parameters{axisIdx} = p;
    end
end

function models = trainFixedNeuralNetworkModels( ...
        inputTraining, outputTraining, parameters, rngSeed, seedOffset)
%TRAINFIXEDNEURALNETWORKMODELS Refit x/y/z networks without hyperparameter search.
%
%   Train fresh network weights using the selected architecture and settings.
%   The initialization methods and per-axis seed convention are preserved.
%   When rngSeed is supplied, every timing repetition uses the same per-axis
%   seeds. These benchmark models do not replace the original final models.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    models = cell(1, 3);

    for axisIdx = 1:3
        if ~isempty(rngSeed)
            rng(rngSeed + seedOffset + axisIdx, 'twister');
        end

        p = parameters{axisIdx};
        models{axisIdx} = fitrnet(inputTraining, outputTraining(:, axisIdx), ...
            'Activations', p.Activations, ...
            'Standardize', p.Standardize, ...
            'LayerSizes', p.LayerSizes, ...
            'Lambda', p.Lambda, ...
            'LayerWeightsInitializer', p.LayerWeightsInitializer, ...
            'LayerBiasesInitializer', p.LayerBiasesInitializer);
    end
end

% =======================================
% Generic field getter
function val = getfieldwithdefault(s, name, defaultVal)
%GETFIELDWITHDEFAULT Return s.(name) when the field exists and is nonempty; otherwise defaultVal.
%   Local copy of getfieldwithdefault.m.

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

% =======================================
% Bayesian optimization options
function optBayes = makeBayesoptOptions(opt, nSamples, isFinalStage)
%MAKEBAYESOPTOPTIONS Build the bayesopt option structure for one neural-network coordinate model.
%   Inner folds are min(bayesoptKFolds, nSamples) when there are at least two.
%   MaxTime and MaxObjectiveEvaluations are scaled by the final-stage multiplier.
%   Plots and parallel evaluation are enabled only in the final stage.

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
