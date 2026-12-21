function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, timing] = ...
        optimizeWknnFingerprintingPositioning(inputTraining, inputTest, ...
        outputTraining, outputTest, optimizationOptions)
%OPTIMIZEWKNNFINGERPRINTINGPOSITIONING Optimize WKNN fingerprinting positioning.
%
%   [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, timing] = ...
%       optimizeWknnFingerprintingPositioning(inputTraining, inputTest, ...
%       outputTraining, outputTest, optimizationOptions)
%
%   Select the neighbor count, distance metric, and weighting function using
%   exhaustive grid search and k-fold cross-validation on the training data.
%   Evaluate the selected configuration on the independent test data afterward.
%
%   Inputs
%   ------
%   inputTraining  : Ntrain-by-D predictor matrix.
%   inputTest      : Ntest-by-D predictor matrix.
%   outputTraining : Ntrain-by-P coordinate matrix, in meters.
%   outputTest     : Ntest-by-P coordinate matrix, in meters.
%   optimizationOptions : Optional structure with the following fields:
%       completeSearch                    [false] Use the complete search ranges.
%       kFolds                            [5]     Cross-validation fold count.
%       kFold                                    Legacy alias for kFolds.
%       randomSeed                               Optional fold-generation seed.
%       measureHyperparameterSelectionTime [false]
%       measureFinalTrainingTime           [false]
%       measureTestTime                    [false]
%       measureComputationalTime                  Legacy fallback for measureTestTime.
%   An explicit measureTestTime value takes precedence over the legacy option.
%   The fold count is limited to the number of training samples. Neighbor
%   counts exceeding the size of the smallest training fold are excluded.
%
%   Outputs
%   -------
%   allResults : Cross-validation table with columns k, metricId, WeightFunc,
%       Pct50_m, Pct90_m, Pct99_m, Mean_m, and Std_m. Error summaries are
%       averaged across folds, with each fold given equal weight.
%   bestResult : One-row test-results table containing the five error metrics,
%       legacy mean_time/std_time in milliseconds per query, and the timing
%       fields HyperparameterSelectionTime_s, FinalTrainingTime_s, MeanTime_s,
%       and StdTime_s in seconds.
%   bestModel : Function handle accepting query predictors and returning
%       coordinate estimates using all training fingerprints.
%   bestParameters : One-row table containing k, metricId, and WeightFunc.
%   bestErrorDistribution : Output of computePositioningError on the test set.
%   timing : Structure containing HyperparameterSelectionTime_s,
%       FinalTrainingTime_s, TestSampleTimes_s, MeanTime_s, StdTime_s, and
%       FinalTrainingTimeStatus. TestSampleTimes_s is an Ntest-by-1 vector
%       aligned with the inputTest rows. Disabled timing values are NaN.
%
%   Timing stages
%   -------------
%   HyperparameterSelectionTime_s uses timeit to repeat the complete fold
%   generation, grid construction, cross-validation, and best-parameter
%   selection. It excludes test evaluation and contains no nested timeit call.
%   Benchmark repetitions do not replace the originally selected parameters.
%   FinalTrainingTime_s is exactly zero when requested: WKNN is a lazy model
%   with no fitted training stage. No setup or no-op benchmark is substituted.
%   TestSampleTimes_s contains one timeit median per test sample, in seconds.
%   MeanTime_s and StdTime_s summarize this distribution across samples,
%   rather than the individual repetitions made internally by timeit.
%   Normal selection and prediction still run when their timing is disabled.
%
%   Dependencies
%   ------------
%   Requires Parallel Computing Toolbox and the external functions
%   createKFoldGroups, wknnFingerprintingPositioning, computePositioningError,
%   showErrorMessage, normalizeOptimizerTimingOptions, benchmarkOptimizerStage,
%   and evaluateOptimizerTestSamples. Constants are local to this file.
%   computePositioningError must return the five metrics in allResults order.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    try
        %% Options and input checks
        % ==========================================================================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end
        timingFlags = normalizeOptimizerTimingOptions(optimizationOptions);

        if ~isfield(optimizationOptions, 'completeSearch') || ...
                isempty(optimizationOptions.completeSearch)
            optimizationOptions.completeSearch = false;
        end

        if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
            kFolds = optimizationOptions.kFolds;
        elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
            kFolds = optimizationOptions.kFold;
        else
            kFolds = 5;
        end

        validateattributes(kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
            mfilename, 'optimizationOptions.kFolds');
        nTrainingFingerprints = size(inputTraining, 1);
        optimizationOptions.kFolds = min(kFolds, nTrainingFingerprints);

        if size(outputTraining, 1) ~= nTrainingFingerprints
            error('inputTraining and outputTraining must have the same number of rows.');
        end
        if size(inputTest, 1) ~= size(outputTest, 1)
            error('inputTest and outputTest must have the same number of rows.');
        end
        if nTrainingFingerprints < 2
            error('At least two training samples are required for k-fold cross-validation.');
        end

        %% Hyperparameter selection and optional benchmark
        % ==========================================================================================
        selected = selectWknnHyperparameters(inputTraining, outputTraining, optimizationOptions);
        allResults = selected.allResults;
        bestParameters = selected.bestParameters;

        timing = struct( ...
            'HyperparameterSelectionTime_s', NaN, ...
            'FinalTrainingTime_s', NaN, ...
            'TestSampleTimes_s', nan(size(inputTest, 1), 1), ...
            'MeanTime_s', NaN, ...
            'StdTime_s', NaN, ...
            'FinalTrainingTimeStatus', "not measured");

        if timingFlags.measureHyperparameterSelectionTime
            selectFcn = @() selectWknnHyperparameters( ...
                inputTraining, outputTraining, optimizationOptions);
            timing.HyperparameterSelectionTime_s = benchmarkOptimizerStage(selectFcn, 1);
        end

        %% Lazy model: retain the training fingerprints without parameter fitting
        % ==========================================================================================
        bestModel = createFinalWknnModel(inputTraining, outputTraining, ...
            selected.bestK, selected.bestMetricIdx, selected.bestWeightFunctionIdx);

        if timingFlags.measureFinalTrainingTime
            timing.FinalTrainingTime_s = 0;
            timing.FinalTrainingTimeStatus = "not applicable: WKNN has no fitted training stage";
        end

        %% Independent test evaluation and per-sample timing
        % ==========================================================================================
        [testEstimations, timing.TestSampleTimes_s] = evaluateOptimizerTestSamples( ...
            bestModel, inputTest, timingFlags.measureTestTime);
        timing.MeanTime_s = mean(timing.TestSampleTimes_s);
        timing.StdTime_s = std(timing.TestSampleTimes_s);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';

        bestResult = array2table( ...
            [testSummary, 1000 * timing.MeanTime_s, 1000 * timing.StdTime_s], ...
            'VariableNames', [selected.resultFields, {'mean_time', 'std_time'}]);
        bestResult.HyperparameterSelectionTime_s = timing.HyperparameterSelectionTime_s;
        bestResult.FinalTrainingTime_s = timing.FinalTrainingTime_s;
        bestResult.MeanTime_s = timing.MeanTime_s;
        bestResult.StdTime_s = timing.StdTime_s;

    catch ERROR
        showErrorMessage(ERROR);
        rethrow(ERROR);
    end
end


%% Local functions
% ==================================================================================================

function selected = selectWknnHyperparameters(inputTraining, outputTraining, optimizationOptions)
%SELECTWKNNHYPERPARAMETERS Run the full grid search on training folds only.
%
%   Return the original cross-validation table and the selected parameters.
%   This helper performs no timing, final-model fitting, or test evaluation,
%   so it can be passed directly to timeit without nesting timing calls.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    nTrainingFingerprints = size(inputTraining, 1);
    kFolds = optimizationOptions.kFolds;

    %% Cross-validation folds and hyperparameter grid
    % ==========================================================================================
    % -- Optional seed; restore the caller's RNG state after selection ------------------------
    if isfield(optimizationOptions, 'randomSeed') && ~isempty(optimizationOptions.randomSeed)
        oldRngState = rng;
        cleanupObj = onCleanup(@() rng(oldRngState)); %#ok<NASGU>
        rng(optimizationOptions.randomSeed);
    end
    foldId = createKFoldGroups(nTrainingFingerprints, kFolds);

    defs = getConstants();
    if optimizationOptions.completeSearch
        kValues = defs.k.completeRange;
        metricIdList = defs.metricFunction.completeRange;
        weightFunctionsIdList = defs.weightFunction.completeRange;
    else
        kValues = defs.k.reducedRange;
        metricIdList = defs.metricFunction.reducedRange;
        weightFunctionsIdList = defs.weightFunction.reducedRange;
    end

    % -- Keep neighbor counts valid in every training fold -------------------------------------
    foldSizes = accumarray(foldId, 1, [kFolds, 1]);
    minFoldTrainingSamples = nTrainingFingerprints - max(foldSizes);
    kValues = kValues(kValues <= minFoldTrainingSamples);

    if isempty(kValues)
        error(['No valid k values remain after applying the k-fold split. ', ...
            'Reduce kFolds or reduce the k search range.']);
    end

    [kGrid, metricGrid, weightGrid] = ndgrid(kValues, metricIdList, weightFunctionsIdList);
    kVec = kGrid(:);
    metricVec = metricGrid(:);
    weightVec = weightGrid(:);
    nComb = numel(kVec);

    % -- Cross-validation result columns -------------------------------------------------------
    allResultFields = defs.allResultsTableField;
    if isstring(allResultFields)
        allResultFields = cellstr(allResultFields);
    end

    nHyperparameterColumns = 3;
    nSummaryColumns = numel(allResultFields) - nHyperparameterColumns;

    if nSummaryColumns <= 0
        error('Invalid allResults table schema in defs.allResultsTableField.');
    end

    resultFields = allResultFields(nHyperparameterColumns + 1:end);

    %% Configuration evaluation on training folds
    % ==========================================================================================
    ITConst = parallel.pool.Constant(inputTraining);
    OTConst = parallel.pool.Constant(outputTraining);
    foldConst = parallel.pool.Constant(foldId);
    rows = cell(nComb, 1);

    parfor idx = 1:nComb
        inputTraining_i = ITConst.Value;
        outputTraining_i = OTConst.Value;
        foldId_i = foldConst.Value;

        k = kVec(idx);
        metricIdx = metricVec(idx);
        weightFunctionIdx = weightVec(idx);

        foldSummaries = nan(kFolds, nSummaryColumns);

        for foldIdx = 1:kFolds
            validationMask = (foldId_i == foldIdx);
            trainingMask = ~validationMask;

            inputFoldTraining = inputTraining_i(trainingMask, :);
            outputFoldTraining = outputTraining_i(trainingMask, :);
            inputValidation = inputTraining_i(validationMask, :);
            outputValidation = outputTraining_i(validationMask, :);

            estimations = wknnFingerprintingPositioning( ...
                inputValidation, inputFoldTraining, outputFoldTraining, ...
                k, metricIdx, weightFunctionIdx);

            err = computePositioningError(estimations, outputValidation);
            currentSummary = err.summary(:).';

            if numel(currentSummary) ~= nSummaryColumns
                error(['computePositioningError(...).summary has %d columns, ', ...
                    'but the results table expects %d.'], ...
                    numel(currentSummary), nSummaryColumns);
            end

            foldSummaries(foldIdx, :) = currentSummary;
        end

        cvSummary = mean(foldSummaries, 1);
        rows{idx} = [double(k), double(metricIdx), double(weightFunctionIdx), cvSummary];
    end

    %% Selected hyperparameters
    % ==========================================================================================
    allResultsMat = cell2mat(rows);
    allResults = array2table(allResultsMat, 'VariableNames', allResultFields);

    meanErrors = allResults.Mean_m;
    validBestCandidates = find(~isnan(meanErrors));
    if isempty(validBestCandidates)
        error('No valid CV result was found. All Mean_m values are NaN.');
    end

    [~, localMinIdx] = min(meanErrors(validBestCandidates));
    minIdx = validBestCandidates(localMinIdx);
    bestParameters = allResults(minIdx, 1:nHyperparameterColumns);

    bestK = allResultsMat(minIdx, 1);
    bestMetricIdx = allResultsMat(minIdx, 2);
    bestWeightFunctionIdx = allResultsMat(minIdx, 3);

    selected = struct();
    selected.allResults = allResults;
    selected.bestParameters = bestParameters;
    selected.resultFields = resultFields;
    selected.bestK = bestK;
    selected.bestMetricIdx = bestMetricIdx;
    selected.bestWeightFunctionIdx = bestWeightFunctionIdx;
end


function defs = getConstants()
%GETCONSTANTS Define only the constants used by this WKNN optimizer.
%
%   Search ranges and the cross-validation table schema are retained from
%   the supplied optimizer. Unused hyperparameter metadata is omitted.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    % -- Cross-validation result columns -----------------------------------------------------------
    defs.allResultsTableField = { ...
        'k', 'metricId', 'WeightFunc', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m'};

    % -- Complete search ranges --------------------------------------------------------------------
    defs.k.completeRange = [1:1:20 25:5:40];
    defs.weightFunction.completeRange = 1:1:3;
    defs.metricFunction.completeRange = [1 2 5 7 9 16 18 21];

    % -- Reduced search ranges ---------------------------------------------------------------------
    defs.k.reducedRange = 1:1:15;
    defs.weightFunction.reducedRange = 3;
    defs.metricFunction.reducedRange = 1:2;
end


function model = createFinalWknnModel( ...
        inputTraining, outputTraining, k, metricIdx, weightFunctionIdx)
%CREATEFINALWKNNMODEL Capture training fingerprints and selected WKNN settings.
%
%   WKNN requires no parameter fitting in this implementation. The returned
%   function handle evaluates the external positioning function only when
%   called with query predictors. Creating the handle does not run prediction.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    model = @(inputQuery) wknnFingerprintingPositioning( ...
        inputQuery, inputTraining, outputTraining, k, metricIdx, weightFunctionIdx);
end
