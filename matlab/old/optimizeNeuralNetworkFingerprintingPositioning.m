function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, resultsStructure] = optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZENEURALNETWORKFINGERPRINTINGPOSITIONING
% Tune neural-network fingerprinting-positioning models using k-fold
% cross-validation over the training data only. The independent test set is
% used only after selecting the hyperparameters.

    try

        % =======================================
        % Initialization and default options
        % =======================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        nTrainingSamples = size(inputTraining, 1);
        validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest);

        opt = normalizeNeuralNetworkOptions(optimizationOptions, nTrainingSamples);
        hyperparameters = getNeuralNetworkHyperparameters();

        % =======================================
        % Hyperparameter grid
        % =======================================
        if opt.completeSearch
            activationFunctionList = hyperparameters.activationFunction.completeRange;
            standardizeList        = hyperparameters.standardize.completeRange;
        else
            activationFunctionList = hyperparameters.activationFunction.reducedRange;
            standardizeList        = hyperparameters.standardize.reducedRange;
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

        allResultFields = hyperparameters.allResultsTableFields;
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

        % =======================================
        % K-fold generation over training data
        % =======================================
        foldId = createKFoldGroups(nTrainingSamples, opt.kFolds, opt.rngSeed);

        % =======================================
        % MAIN LOOP with parallel computing
        % =======================================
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

                % =======================================
                % Cross-validation over training data
                % =======================================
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
                        error('computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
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

        % =======================================
        % Results table from cross-validation
        % =======================================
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

        % =======================================
        % Best hyperparameters from CV
        % =======================================
        meanErrors = allResults.Mean_m;
        validCandidates = find(~isnan(meanErrors));

        if isempty(validCandidates)
            error('No valid CV result was found. All Mean_m values are NaN.');
        end

        [~, localBestIdx] = min(meanErrors(validCandidates));
        bestIdx = validCandidates(localBestIdx);

        bestParameters = allResults(bestIdx, 1:nHyperparameterColumns);

        % =======================================
        % Final model trained with full training set
        % =======================================
        finalSeedOffset = 2000000 + bestIdx * 1000;

        [bestX, bestY, bestZ] = trainXyzFitrnetModels( ...
            inputTraining, outputTraining, ...
            activationVecX(bestIdx), activationVecY(bestIdx), activationVecZ(bestIdx), ...
            standardizeVecX(bestIdx), standardizeVecY(bestIdx), standardizeVecZ(bestIdx), ...
            opt, true, finalSeedOffset);

        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        % =======================================
        % Final test-set evaluation
        % =======================================
        [testEstimations, computationalTimes] = evaluateFinalXyzNeuralNetworkModel( ...
            bestX, bestY, bestZ, inputTest, opt.measureComputationalTime);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';

        if numel(testSummary) ~= nSummaryColumns
            error('Final computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                numel(testSummary), nSummaryColumns);
        end

        bestResult = array2table( ...
            [testSummary, mean(computationalTimes, 'omitnan'), std(computationalTimes, 'omitnan')], ...
            'VariableNames', resultFields);

        % =======================================
        % Results structure
        % =======================================
        resultsStructure = struct();
        resultsStructure.catalog.activations = activationFunctionList;
        resultsStructure.catalog.standardize = standardizeList;
        resultsStructure.headers = allResultFields;
        resultsStructure.optionsUsed = opt;
        resultsStructure.cvFoldId = foldId;
        resultsStructure.comboStatus = vertcat(rowsStatus{:});
        resultsStructure.selectedCvIndex = bestIdx;
        resultsStructure.selectedCvRow = allResults(bestIdx, :);
        resultsStructure.bestModels = struct('xModel', bestX, 'yModel', bestY, 'zModel', bestZ);
        resultsStructure.finalComputationalTimes_s = computationalTimes;
        resultsStructure.layerSizesLog = makeLayerSizesLog(bestX, bestY, bestZ);

    catch ERROR
        if exist('showErrorMessage', 'file') == 2
            showErrorMessage(ERROR);
        else
            warning('%s', getReport(ERROR, 'extended', 'hyperlinks', 'off'));
        end
        rethrow(ERROR);
    end
end

% =======================================
% Aux functions
% =======================================

% =======================================
% Options
function opt = normalizeNeuralNetworkOptions(optimizationOptions, nTrainingSamples)

    opt = struct();

    opt.completeSearch = getfieldwithdefault(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault(optimizationOptions, 'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault(optimizationOptions, 'measureComputationalTime', false);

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

    if isfield(optimizationOptions, 'bayesoptKFolds') && ~isempty(optimizationOptions.bayesoptKFolds)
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
    opt.maxObjectiveEvaluations = getfieldwithdefault(optimizationOptions, 'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault(optimizationOptions, 'rngSeed', []);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    opt.nnetOptimizeHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'nnetOptimizeHyperparameters', ["Lambda", "LayerSizes"]);
    opt.nnetOptimizeHyperparameters = string(opt.nnetOptimizeHyperparameters);
    opt.nnetOptimizeHyperparameters = opt.nnetOptimizeHyperparameters(:).';

    validateNeuralNetworkHpoList(opt.nnetOptimizeHyperparameters);
end

% =======================================
% Input validation
function validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest)

    if size(inputTraining, 1) ~= size(outputTraining, 1)
        error('inputTraining and outputTraining must have the same number of rows.');
    end

    if size(inputTest, 1) ~= size(outputTest, 1)
        error('inputTest and outputTest must have the same number of rows.');
    end

    if size(inputTraining, 2) ~= size(inputTest, 2)
        error('inputTraining and inputTest must have the same number of columns.');
    end

    if size(outputTraining, 2) ~= 3 || size(outputTest, 2) ~= 3
        error('This implementation expects outputTraining and outputTest to have three columns: [x y z].');
    end

    if size(inputTraining, 1) < 2
        error('At least two training samples are required for k-fold cross-validation.');
    end
end

% =======================================
% K-fold generation
function foldId = createKFoldGroups(nSamples, kFolds, rngSeed)

    if ~isempty(rngSeed)
        oldRngState = rng;
        cleanupObj = onCleanup(@() rng(oldRngState)); %#ok<NASGU>
        rng(rngSeed, 'twister');
    end

    shuffledIndices = randperm(nSamples);
    foldId = zeros(nSamples, 1);

    baseFoldSize = floor(nSamples / kFolds);
    remainder = mod(nSamples, kFolds);

    startIdx = 1;

    for foldIdx = 1:kFolds
        thisFoldSize = baseFoldSize + double(foldIdx <= remainder);
        stopIdx = startIdx + thisFoldSize - 1;
        foldId(shuffledIndices(startIdx:stopIdx)) = foldIdx;
        startIdx = stopIdx + 1;
    end
end

% =======================================
% Model training
function [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
    inputTraining, outputTraining, ...
    activationX, activationY, activationZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    opt, isFinalStage, seedOffset)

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

% =======================================
% One-coordinate model training
function model = trainOneFitrnetModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    activationFunction, standardizeFlag, opt, isFinalStage, seedOffset)

    if ~isempty(opt.rngSeed)
        rng(opt.rngSeed + seedOffset, 'twister');
    end

    if opt.optimizeRemainingHyperparameters && ~isempty(opt.nnetOptimizeHyperparameters) && size(inputTraining, 1) >= 2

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

% =======================================
% Neural-network hyperparameter validation
function validateNeuralNetworkHpoList(hpoList)

    selected = lower(string(hpoList));
    forbidden = ["activations", "standardize"];

    if any(ismember(selected, forbidden))
        error(['Do not include Activations or Standardize in optimizationOptions.nnetOptimizeHyperparameters ', ...
               'when they are selected by the outer grid.']);
    end

    if any(selected == "auto")
        error(['Do not use optimizationOptions.nnetOptimizeHyperparameters="auto" here, because it can override ', ...
               'Activations and Standardize, which are selected by the outer grid.']);
    end
end

% =======================================
% Bayesian optimization options
function optBayes = makeBayesoptOptions(opt, nSamples, isFinalStage)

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
    optBayes.MaxTime = opt.trainingTime * timeMultiplier;
    optBayes.UseParallel = logical(opt.useParallel) && logical(isFinalStage);

    if ~isempty(opt.maxObjectiveEvaluations)
        optBayes.MaxObjectiveEvaluations = opt.maxObjectiveEvaluations * timeMultiplier;
    end

    if innerKFolds >= 2
        optBayes.CVPartition = cvpartition(nSamples, 'KFold', innerKFolds);
    end
end

% =======================================
% Final model evaluation
function [estimations, computationalTimes] = evaluateFinalXyzNeuralNetworkModel( ...
    xModel, yModel, zModel, inputTest, measureComputationalTime)

    nTest = size(inputTest, 1);

    if measureComputationalTime

        estimations = zeros(nTest, 3);
        computationalTimes = nan(nTest, 1);

        for testIdx = 1:nTest
            f = @() estimatePositionUsingXyzMachineLearningBasedModels( ...
                xModel, yModel, zModel, inputTest(testIdx, :));

            computationalTimes(testIdx) = timeit(f);
            estimations(testIdx, :) = f();
        end

    else

        estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
            xModel, yModel, zModel, inputTest);

        computationalTimes = nan(nTest, 1);
    end
end

% =======================================
% Layer-size logging
function layerSizesLog = makeLayerSizesLog(xModel, yModel, zModel)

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

% =======================================
% Generic field getter
function val = getfieldwithdefault(s, name, defaultVal)

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

% =======================================
% Neural-network hyperparameters
function hyperparameters = getNeuralNetworkHyperparameters()

    % =======================================
    % Metadata
    % =======================================
    hyperparameters.hyperparameterList = ["activationFunction", "standardization", "Lambda", "LayerSizes"];
    hyperparameters.hyperparameterList_optimizationType = [3 3 2 2];

    % =======================================
    % Results table
    % =======================================
    hyperparameters.allResultsTableFields = { ...
        'xActivationFunction', 'xStandardize', ...
        'yActivationFunction', 'yStandardize', ...
        'zActivationFunction', 'zStandardize', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    % =======================================
    % Complete search space
    % =======================================
    hyperparameters.activationFunction.completeRange = ["relu", "tanh", "sigmoid", "none"];
    hyperparameters.standardize.completeRange = [true, false];

    % =======================================
    % Reduced search space
    % =======================================
    hyperparameters.activationFunction.reducedRange = ["relu", "tanh"];
    hyperparameters.standardize.reducedRange = true;
end
