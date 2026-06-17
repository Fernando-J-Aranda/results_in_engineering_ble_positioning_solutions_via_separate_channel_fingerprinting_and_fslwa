function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, resultsStructure] = optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZEGAUSSIANPROCESSFINGERPRINTINGPOSITIONING
% Tune Gaussian Process Regression fingerprinting-positioning models using
% k-fold cross-validation over the training data only. The independent test
% set is used only after selecting the hyperparameters.

    try

        % =======================================
        % Initialization and default options
        % =======================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        nTrainingSamples = size(inputTraining, 1);
        validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest);

        opt = normalizeGprOptions(optimizationOptions, nTrainingSamples);
        hyperparameters = getGaussianProcessHyperparameters();

        % =======================================
        % Hyperparameter grid
        % =======================================
        if opt.completeSearch
            basisFunctionList  = hyperparameters.basisFunction.completeRange;
            kernelFunctionList = hyperparameters.kernelFunction.completeRange;
            standardizeList    = hyperparameters.standardize.completeRange;
            fitMethodList      = hyperparameters.fitMethod.completeRange;
            predictMethodList  = hyperparameters.predictMethod.completeRange;
        else
            basisFunctionList  = hyperparameters.basisFunction.reducedRange;
            kernelFunctionList = hyperparameters.kernelFunction.reducedRange;
            standardizeList    = hyperparameters.standardize.reducedRange;
            fitMethodList      = hyperparameters.fitMethod.reducedRange;
            predictMethodList  = hyperparameters.predictMethod.reducedRange;
        end

        basisFunctionList  = string(basisFunctionList(:));
        kernelFunctionList = string(kernelFunctionList(:));
        standardizeList    = logical(standardizeList(:));
        fitMethodList      = string(fitMethodList(:));
        predictMethodList  = string(predictMethodList(:));

        if isempty(basisFunctionList) || isempty(kernelFunctionList) || isempty(standardizeList) || ...
                isempty(fitMethodList) || isempty(predictMethodList)
            error('At least one GPR hyperparameter list is empty.');
        end

        % =======================================
        % One-coordinate configurations
        % =======================================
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

        % =======================================
        % XYZ configuration expansion
        % =======================================
        if opt.allowXYZvariability

            nCombRequested = nCoordComb^3;

            if nCombRequested > opt.maxCombinations
                error(['The requested GPR grid has %.0f combinations. Reduce the search space, ', ...
                       'set allowXYZvariability=false, or increase optimizationOptions.maxCombinations.'], ...
                       nCombRequested);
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

        allResultFields = hyperparameters.allResultsTableFields;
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
            basisVecX, kernelVecX, standardizeVecX, fitMethodVecX, predictMethodVecX, ...
            basisVecY, kernelVecY, standardizeVecY, fitMethodVecY, predictMethodVecY, ...
            basisVecZ, kernelVecZ, standardizeVecZ, fitMethodVecZ, predictMethodVecZ, ...
            'VariableNames', allResultFields(1:nHyperparameterColumns));

        metricTable = array2table(cvMetricsMat, 'VariableNames', resultFields);
        allResults  = [hyperparameterTable, metricTable];

        if ~ismember('Mean_m', allResults.Properties.VariableNames)
            error('The GPR CV results table must contain a variable named Mean_m.');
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

        [bestX, bestY, bestZ] = trainXyzFitrgpModels( ...
            inputTraining, outputTraining, ...
            basisVecX(bestIdx), basisVecY(bestIdx), basisVecZ(bestIdx), ...
            kernelVecX(bestIdx), kernelVecY(bestIdx), kernelVecZ(bestIdx), ...
            standardizeVecX(bestIdx), standardizeVecY(bestIdx), standardizeVecZ(bestIdx), ...
            fitMethodVecX(bestIdx), fitMethodVecY(bestIdx), fitMethodVecZ(bestIdx), ...
            predictMethodVecX(bestIdx), predictMethodVecY(bestIdx), predictMethodVecZ(bestIdx), ...
            opt, true, finalSeedOffset);

        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        % =======================================
        % Final test-set evaluation
        % =======================================
        [testEstimations, computationalTimes] = evaluateFinalXyzGprModel( ...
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
        resultsStructure.bestModels = struct('xModel', bestX, 'yModel', bestY, 'zModel', bestZ);
        resultsStructure.finalComputationalTimes_s = computationalTimes;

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
function opt = normalizeGprOptions(optimizationOptions, nTrainingSamples)

    opt = struct();

    opt.completeSearch = getfieldwithdefault(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault(optimizationOptions, 'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault(optimizationOptions, 'measureComputationalTime', false);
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
    opt.maxTime = getfieldwithdefault(optimizationOptions, 'maxTime', 5);
    opt.maxObjectiveEvaluations = getfieldwithdefault(optimizationOptions, 'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault(optimizationOptions, 'rngSeed', []);
    opt.maxCombinations = getfieldwithdefault(optimizationOptions, 'maxCombinations', 1e6);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    if isfield(optimizationOptions, 'gprOptimizeHyperparameters') && ~isempty(optimizationOptions.gprOptimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.gprOptimizeHyperparameters);
    elseif isfield(optimizationOptions, 'optimizeHyperparameters') && ~isempty(optimizationOptions.optimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.optimizeHyperparameters);
    else
        opt.gprOptimizeHyperparameters = "Sigma";
    end

    opt.gprOptimizeHyperparameters = opt.gprOptimizeHyperparameters(:).';
    validateGprHpoList(opt.gprOptimizeHyperparameters);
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
function [xModel, yModel, zModel] = trainXyzFitrgpModels( ...
    inputTraining, outputTraining, ...
    basisX, basisY, basisZ, ...
    kernelX, kernelY, kernelZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    fitMethodX, fitMethodY, fitMethodZ, ...
    predictMethodX, predictMethodY, predictMethodZ, ...
    opt, isFinalStage, seedOffset)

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

% =======================================
% One-coordinate model training
function model = trainOneFitrgpModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    basisFunction, kernelFunction, standardizeFlag, fitMethod, predictMethod, ...
    opt, isFinalStage, seedOffset)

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

% =======================================
% GPR hyperparameter validation
function validateGprHpoList(hpoList)

    hpoLower = lower(string(hpoList));

    if any(hpoLower == "all")
        error(['Do not use "all" for optimizationOptions.gprOptimizeHyperparameters here, ', ...
               'because it can override hyperparameters controlled by the outer grid.']);
    end

    forbidden = ["basisfunction", "kernelfunction", "standardize"];

    if any(ismember(hpoLower, forbidden))
        error(['Do not include BasisFunction, KernelFunction, or Standardize in ', ...
               'optimizationOptions.gprOptimizeHyperparameters when they are selected by the outer grid.']);
    end
end

% =======================================
% GPR hyperparameter compatibility
function hpoList = getCompatibleGprHpoList(hpoList, kernelFunction)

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
    optBayes.MaxTime = opt.maxTime * timeMultiplier;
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
function [estimations, computationalTimes] = evaluateFinalXyzGprModel( ...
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
% Generic field getter
function val = getfieldwithdefault(s, name, defaultVal)

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

% =======================================
% Gaussian Process hyperparameters
function hyperparameters = getGaussianProcessHyperparameters()

    % =======================================
    % Metadata
    % =======================================
    hyperparameters.hyperparameterList = [ ...
        "BasisFunction", "KernelFunction", "Standardize", "FitMethod", "PredictMethod", ...
        "KernelParameters", "Sigma", "ActiveSetSize", "ActiveSetMethod"];
    hyperparameters.hyperparameterList_optimizationType = [3 3 3 3 3 2 2 2 2];

    % =======================================
    % Results table
    % =======================================
    hyperparameters.allResultsTableFields = { ...
        'X_BasisFunction', 'X_KernelFunction', 'X_Standardize', 'X_FitMethod', 'X_PredictMethod', ...
        'Y_BasisFunction', 'Y_KernelFunction', 'Y_Standardize', 'Y_FitMethod', 'Y_PredictMethod', ...
        'Z_BasisFunction', 'Z_KernelFunction', 'Z_Standardize', 'Z_FitMethod', 'Z_PredictMethod', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    % =======================================
    % Complete search space
    % =======================================
    hyperparameters.basisFunction.completeRange = ["none", "constant", "linear", "pureQuadratic"];
    hyperparameters.kernelFunction.completeRange = [ ...
        "squaredexponential", "matern32", "matern52", "exponential", ...
        "rationalquadratic", "ardmatern32", "ardmatern52", "ardsquaredexponential"];
    hyperparameters.standardize.completeRange = [true, false];
    hyperparameters.fitMethod.completeRange = ["none", "exact", "sd", "sr", "fic"];
    hyperparameters.predictMethod.completeRange = ["exact", "bcd", "sd", "sr", "fic"];

    % =======================================
    % Reduced search space
    % =======================================
    hyperparameters.basisFunction.reducedRange = ["none", "constant", "linear"];
    hyperparameters.kernelFunction.reducedRange = "squaredexponential";
    hyperparameters.standardize.reducedRange = true;
    hyperparameters.fitMethod.reducedRange = "exact";
    hyperparameters.predictMethod.reducedRange = "exact";
end
