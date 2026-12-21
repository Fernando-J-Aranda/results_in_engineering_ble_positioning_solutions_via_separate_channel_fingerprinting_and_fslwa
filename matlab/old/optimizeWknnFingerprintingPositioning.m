function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = optimizeWknnFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZEWKNNFINGERPRINTINGPOSITIONING
% Tune Weighted k-NN hyperparameters for RSS fingerprinting positioning
% using exhaustive grid search and k-fold cross-validation over the
% training data only.
%
% New/updated optimizationOptions fields:
%   .kFolds                    Number of cross-validation folds.
%                              Default: 5.
%   .completeSearch            If true, use complete hyperparameter ranges.
%   .measureComputationalTime  If true, computational time is measured only
%                              for the final selected model on the test set.
%
% Important:
%   - allResults contains cross-validation performance over the training set.
%   - bestParameters are selected from cross-validation.
%   - bestResult and bestErrorDistribution are computed once on the test set.
%   - Computational time is not measured during cross-validation.

    try
        
        % ====================================================================
        % Initialization and default options
        % ====================================================================
        %{
            Default options:
            completeSearch = false
            measureComputationalTime = false
            kFolds = 5;
            
        %}
        

        % All default options
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        if ~isfield(optimizationOptions, 'completeSearch') || isempty(optimizationOptions.completeSearch)
            optimizationOptions.completeSearch = false;
        end

        if ~isfield(optimizationOptions, 'measureComputationalTime') || isempty(optimizationOptions.measureComputationalTime)
            optimizationOptions.measureComputationalTime = false;
        end

        if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
            kFolds = optimizationOptions.kFolds;
        elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
            kFolds = optimizationOptions.kFold;
        else
            kFolds = 5;
        end

        validateattributes(kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, mfilename, 'optimizationOptions.kFolds');
        nTrainingFingerprints = size(inputTraining, 1);

        % If the requested number of folds is larger than the number of
        % training samples, use leave-one-out style CV.
        kFolds = min(kFolds, nTrainingFingerprints);
        optimizationOptions.kFolds = kFolds;

       
        if size(outputTraining, 1) ~= nTrainingFingerprints
            error('inputTraining and outputTraining must have the same number of rows.');
        end

        if size(inputTest, 1) ~= size(outputTest, 1)
            error('inputTest and outputTest must have the same number of rows.');
        end

        if nTrainingFingerprints < 2
            error('At least two training samples are required for k-fold cross-validation.');
        end

       
        % Create k-fold groups from the training data only
        % Optional reproducibility: if optimizationOptions.randomSeed exists,
        % use it only for creating the folds and then restore the RNG state.
        if isfield(optimizationOptions, 'randomSeed') && ~isempty(optimizationOptions.randomSeed)
            oldRngState = rng;
            cleanupObj = onCleanup(@() rng(oldRngState)); 
            rng(optimizationOptions.randomSeed);
        end
        foldId = createKFoldGroups(nTrainingFingerprints, kFolds);


        % Define hyperparameter grid
        hyperparamters = getWknnHyperparameters();
        if optimizationOptions.completeSearch
            kValues               = hyperparamters.k.completeRange;
            metricIdList          = hyperparamters.metricFunction.completeRange;
            weightFunctionsIdList = hyperparamters.weightFunction.completeRange;
        else
            kValues               = hyperparamters.k.reducedRange;
            metricIdList          = hyperparamters.metricFunction.reducedRange;
            weightFunctionsIdList = hyperparamters.weightFunction.reducedRange;
        end

        % Avoid invalid k values inside CV folds.
        % The smallest training fold occurs when the largest validation fold
        % is removed.
        foldSizes = accumarray(foldId, 1, [kFolds, 1]);
        minFoldTrainingSamples = nTrainingFingerprints - max(foldSizes);

        kValues = kValues(kValues <= minFoldTrainingSamples);

        if isempty(kValues)
            error('No valid k values remain after applying the k-fold split. Reduce kFolds or reduce the k search range.');
        end

        % Create flattened list of all hyperparameter triplets
        [kGrid, metricGrid, weightGrid] = ndgrid(kValues, metricIdList, weightFunctionsIdList);
        kVec      = kGrid(:);
        metricVec = metricGrid(:);
        weightVec = weightGrid(:);
        nComb     = numel(kVec);

        % Table schema
        allResultFields = hyperparamters.allResultsTableField;
        if isstring(allResultFields)
            allResultFields = cellstr(allResultFields);
        end

        nHyperparameterColumns = 3;
        nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns ;

        if nSummaryColumns <= 0
            error('Invalid allResults table schema in hyperparamters.allResultsTableField.');
        end

        resultFields = allResultFields(nHyperparameterColumns + 1:end);

        % Broadcast training data and fold labels to workers
        ITConst   = parallel.pool.Constant(inputTraining);
        OTConst   = parallel.pool.Constant(outputTraining);
        foldConst = parallel.pool.Constant(foldId);
        rows = cell(nComb, 1);

        % ====================================================================
        % MAIN LOOP: cross-validation over training data only
        % ====================================================================
        parfor idx = 1:nComb

            inputTraining_i  = ITConst.Value;
            outputTraining_i = OTConst.Value;
            foldId_i         = foldConst.Value;

            k                 = kVec(idx);
            metricIdx         = metricVec(idx);
            weightFunctionIdx = weightVec(idx);

            foldSummaries = nan(kFolds, nSummaryColumns);

            for foldIdx = 1:kFolds

                validationMask = (foldId_i == foldIdx);
                trainingMask   = ~validationMask;

                inputFoldTraining  = inputTraining_i(trainingMask, :);
                outputFoldTraining = outputTraining_i(trainingMask, :);

                inputValidation    = inputTraining_i(validationMask, :);
                outputValidation   = outputTraining_i(validationMask, :);

                estimations = wknnFingerprintingPositioning( ...
                    inputValidation, ...
                    inputFoldTraining, outputFoldTraining, ...
                    k, metricIdx, weightFunctionIdx);

                err = computePositioningError(estimations, outputValidation);
                currentSummary = err.summary(:).';

                if numel(currentSummary) ~= nSummaryColumns
                    error('computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                        numel(currentSummary), nSummaryColumns);
                end

                foldSummaries(foldIdx, :) = currentSummary;
            end

            % Average the validation results over the k folds.
            cvSummary = mean(foldSummaries, 1);
            rows{idx} = [double(k), double(metricIdx), double(weightFunctionIdx), cvSummary];
        end

        
        % ====================================================================
        % Get best hyperparamters and final model
        % ====================================================================
        allResultsMat = cell2mat(rows);
        allResults = array2table(allResultsMat, 'VariableNames', allResultFields);

        % Select best hyperparameters from CV results
        meanErrors = allResults.Mean_m;
        validBestCandidates = find(~isnan(meanErrors));

        if isempty(validBestCandidates)
            error('No valid CV result was found. All Mean_m values are NaN.');
        end

        [~, localMinIdx] = min(meanErrors(validBestCandidates));
        minIdx = validBestCandidates(localMinIdx);

        bestParameters = allResults(minIdx, 1:nHyperparameterColumns);

        % Use numeric values directly from the matrix to avoid depending on
        % exact table variable names such as k, metricId, WeightFunc, etc.
        bestK                 = allResultsMat(minIdx, 1);
        bestMetricIdx         = allResultsMat(minIdx, 2);
        bestWeightFunctionIdx = allResultsMat(minIdx, 3);

        % Final model using the full training set
        bestModel = @(inputQuery) wknnFingerprintingPositioning( ...
            inputQuery, ...
            inputTraining, outputTraining, ...
            bestK, bestMetricIdx, bestWeightFunctionIdx);

        % Final evaluation on the test set only
        [testEstimations, computationalTimes] = evaluateFinalWknnModel( ...
            inputTest, ...
            inputTraining, outputTraining, ...
            bestK, bestMetricIdx, bestWeightFunctionIdx, ...
            optimizationOptions.measureComputationalTime);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);

        testSummary = bestErrorDistribution.summary(:).';

        bestResult = array2table( ...
            [testSummary, mean(computationalTimes), std(computationalTimes)], ...
            'VariableNames', [resultFields,"mean_time","std_time"]);

    catch ERROR
        showErrorMessage(ERROR);
        rethrow(ERROR);
    end
end

% ====================================================================
% ====================================================================
% Aux functions
% ====================================================================

% Local helper: balanced random k-fold assignment
function foldId = createKFoldGroups(nSamples, kFolds)

    shuffledIndices = randperm(nSamples);
    foldId = zeros(nSamples, 1);

    baseFoldSize = floor(nSamples / kFolds);
    remainder    = mod(nSamples, kFolds);

    startIdx = 1;

    for foldIdx = 1:kFolds
        thisFoldSize = baseFoldSize + double(foldIdx <= remainder);
        stopIdx = startIdx + thisFoldSize - 1;

        foldId(shuffledIndices(startIdx:stopIdx)) = foldIdx;

        startIdx = stopIdx + 1;
    end
end


% Local helper: final test-set inference and optional timing
function [estimations, computationalTimes] = evaluateFinalWknnModel( ...
    inputQuery, inputTraining, outputTraining, ...
    k, metricIdx, weightFunctionIdx, measureComputationalTime)

    nQuery = size(inputQuery, 1);

    if measureComputationalTime

        computationalTimes = zeros(nQuery, 1);
        estimations = zeros(nQuery, size(outputTraining, 2));

        for queryIdx = 1:nQuery

            f = @() wknnFingerprintingPositioning( ...
                inputQuery(queryIdx, :), ...
                inputTraining, outputTraining, ...
                k, metricIdx, weightFunctionIdx);

            computationalTimes(queryIdx) = timeit(f) * 1000;  % ms/query
            estimations(queryIdx, :) = f();
        end

    else

        estimations = wknnFingerprintingPositioning( ...
            inputQuery, ...
            inputTraining, outputTraining, ...
            k, metricIdx, weightFunctionIdx);

        computationalTimes = nan(nQuery, 1);
    end
end

% Get WKNN Hyperparameters
function  hyperparamters = getWknnHyperparameters()
    
    % Wk-NN Algorithm
    %-----------------------------------------------------------------------------------------------------------------
    hyperparamters.hyperparameterList                  = ["metricFunction","weightFunction","k"];
    hyperparamters.hyperparameterList_optimizationType = [1,1,3];
    hyperparamters.allResultsTableField                = {'k','metricId','WeightFunc','Pct50_m','Pct90_m','Pct99_m','Mean_m','Std_m'};
    % Full search
    hyperparamters.k.completeRange              = [1:1:20 25:5:40];
    hyperparamters.weightFunction.completeRange = 1:1:3;
    hyperparamters.metricFunction.completeRange = [1 2 5 7 9 16 18 21];
    % Reduced search space
    hyperparamters.k.reducedRange              = 1:1:15;
    hyperparamters.weightFunction.reducedRange = 3;
    hyperparamters.metricFunction.reducedRange = 1:2;
    %-----------------------------------------------------------------------------------------------------------------

end