function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = optimizeSvmFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
%OPTIMIZESVMFINGERPRINTINGPOSITIONING Search for the best SVM model(s) for fingerprinting-based positioning.
%
% This routine trains three SVM regression models (for x, y, z) and evaluates
% them on a test set to minimize positioning error. It supports two modes:
%
%   1) completeSearch=true  :
%        You explicitly enumerate (KernelFunction, Standardize) per axis (x/y/z),
%        while letting Bayesian optimization tune BoxConstraint, Epsilon and
%        KernelScale for each axis.
%
%   2) completeSearch=false :
%        One-shot Bayesian optimization where KernelFunction, Standardize,
%        BoxConstraint, Epsilon and KernelScale are all tuned automatically
%        (independently for each axis).
%
% Syntax:
%   [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = ...
%       optimizeSvmFingerprintingPositioning(trainX, trainY, testX, testY, optimizationOptions)
%
% Inputs:
%   inputTraining   : Ntrain-by-D feature matrix (e.g., RSSI, magnetometer, …).
%   outputTraining  : Ntrain-by-3 matrix of ground-truth coordinates [x y z].
%   inputTest       : Ntest-by-D feature matrix for evaluation.
%   outputTest      : Ntest-by-3 matrix of ground-truth coordinates [x y z].
%   optimizationOptions : struct with optional fields (defaults in brackets):
%       .completeSearch        [false]  % If true, enumerate KernelFunction/Standardize grids
%       .allowXYZvariability   [true]   % If false, force same (KernelFunction,Standardize) for x,y,z
%       .measureComputationalTime [false]% If true, measure per-sample inference time (ms)
%       .kFolds                [10]     % CV folds for hyperparameter optimization
%       .maxTime               [120]    % MaxTime (seconds) for Bayesian optimization (per axis)
%       .maxObjectiveEvaluations [30]   % Budget for Bayesian optimization (per axis)
%       .acquisitionFunctionName ['expected-improvement-plus'] % BO acquisition
%       .useParallel           [false]  % UseParallel for hyperparameter optimization
%       .rngSeed               [1]      % RNG seed for reproducibility
%       .showPlots             [false]  % Show Bayesian optimization plots
%       .verbose               [0]      % 0,1,2
%
% Outputs:
%   allResults : table with one row per evaluated configuration and columns:
%       xKernel, xKernelScale, xBoxConstraint, xEpsilon, xStandardize,
%       yKernel, yKernelScale, yBoxConstraint, yEpsilon, yStandardize,
%       zKernel, zKernelScale, zBoxConstraint, zEpsilon, zStandardize,
%       MeanError, StdError, MeanTimeMs, StdTimeMs
%
%   bestResult : 1x4 numeric vector = [MeanError, StdError, MeanTimeMs, StdTimeMs]
%   bestModel  : function handle @(X) -> N-by-3 estimates using the best {x,y,z} models
%   bestParameters : struct with fields x,y,z, each containing:
%       .KernelFunction, .KernelScale, .BoxConstraint, .Epsilon, .Standardize
%   bestErrorDistribution : struct returned by computePositioningError() for the best model
%
% Notes
%   • We assume computePositioningError(...) returns a struct with a field
%     'summary' whose first two elements are [meanError, stdError].
%   • Fingerprinting usually benefits from feature scaling; letting BO decide
%     Standardize (or enforcing it) typically stabilizes training.
%
% Author: Fernando J. Aranda (improved version)
% Contact: fer@unex.es
% Updated: 27/09/2025
%
% -------------------------------------------------------------------------

try

    %% Project definitions and constants
    defs = getConstants();
    if ~isfield(optimizationOptions, 'completeSearch')
       optimizationOptions.completeSearch = false;
    end
    if ~isfield(optimizationOptions, 'measureComputationalTime')
       optimizationOptions.measureComputationalTime = false;
    end

    
    if nargin < 5 || isempty(optimizationOptions), optimizationOptions = struct; end
    opt = setDefaultOptions(optimizationOptions);

    validateInputs(inputTraining, outputTraining, inputTest, outputTest);

    rng(opt.rngSeed, 'twister'); % reproducibility

    %% Define hyperparameter grid and prepare PARFOR constants
    % Choose between 'complete' or 'reduced' grids as defined in GETCONSTANTS()
    if (optimizationOptions.completeSearch)
       kernelFunctionList  = defs.fingerprintingAlgorithms.svm.kernelFunction.completeRange;
       standardizeList     = defs.fingerprintingAlgorithms.svm.standardization.completeRange;
    else
       kernelFunctionList  = defs.fingerprintingAlgorithms.svm.kernelFunction.reducedRange;
       standardizeList     = defs.fingerprintingAlgorithms.svm.standardization.reducedRange;
    end

    if (optimizationOptions.allowXYZvariability)
        % Create flattened list of all h (KernelFunc, standardize)
        [kernelFunctionListGridX,kernelFunctionListGridY,kernelFunctionListGridZ,...
            standardizeListGridX,standardizeListGridY,standardizeListGridZ] = ndgrid(kernelFunctionList,kernelFunctionList,kernelFunctionList, ...
                                                            standardizeList,standardizeList,standardizeList);
        kernelFunctionListVecX = kernelFunctionListGridX(:);
        kernelFunctionListVecY = kernelFunctionListGridY(:);
        kernelFunctionListVecZ = kernelFunctionListGridZ(:);
        standardizeListGridX = standardizeListGridX(:);
        standardizeListGridY = standardizeListGridY(:);
        standardizeListGridZ = standardizeListGridZ(:);
        nComb                 = numel(kernelFunctionListVecX);
        models = repmat(struct('x',[],'y',[],'z',[]), nComb, 1);  
    else
        % Create flattened list of all h (KernelFunc, standardize)
        [kernelFunctionListGrid,standardizeListGrid] = ndgrid(kernelFunctionList,standardizeList);
        kernelFunctionListVecX = kernelFunctionListGrid(:);
        kernelFunctionListVecY = kernelFunctionListGrid(:);
        kernelFunctionListVecZ = kernelFunctionListGrid(:);
        standardizeListGridX   = standardizeListGrid(:);
        standardizeListGridY   = standardizeListGrid(:);
        standardizeListGridZ   = standardizeListGrid(:);
        nComb                  = numel(kernelFunctionListVecX);
        models = repmat(struct('x',[],'y',[],'z',[]), nComb, 1);  
    end

    % Efficiently broadcast large inputs to workers via PARALLEL.POOL.CONSTANT.
    ITConst = parallel.pool.Constant(inputTraining);
    OTConst = parallel.pool.Constant(outputTraining);
    XTestC  = parallel.pool.Constant(inputTest);
    YTestC  = parallel.pool.Constant(outputTest);
    optionC = parallel.pool.Constant(optimizationOptions.measureComputationalTime);
    
    % Each PARFOR iteration will write exactly one numeric row here.
    rows_numeric = cell(nComb,1);
    rows_string  = cell(nComb,1);

    % MAIN LOOP
    parfor idx = 1:nComb

        % Read per‑worker constants (cheap).
        inputTraining_i          = ITConst.Value;
        outputTraining_i         = OTConst.Value;
        inputTest_i              = XTestC.Value;
        outputTest_i             = YTestC.Value;
        measureComputationalTime = optionC.Value;

        % Hyperparameters
        kernelFunctionX = kernelFunctionListVecX(idx);
        kernelFunctionY = kernelFunctionListVecY(idx);
        kernelFunctionZ = kernelFunctionListVecZ(idx);
        standardizeX    = standardizeListGridX(idx);
        standardizeY    = standardizeListGridY(idx);
        standardizeZ    = standardizeListGridZ(idx);

        % CV partition for the BO objective
        c = cvpartition(size(inputTraining_i,1), 'KFold', opt.kFolds);
    
        % Common BO options
        hoOpts = struct( ...
            'CVPartition', c, ...
            'AcquisitionFunctionName', opt.acquisitionFunctionName, ...
            'MaxObjectiveEvaluations', opt.maxObjectiveEvaluations, ...
            'MaxTime', opt.maxTime, ...
            'Verbose', opt.verbose, ...
            'ShowPlots', opt.showPlots, ...
            'UseParallel', opt.useParallel);

        % Train per-axis SVMs
              
        [xMdl, xParams] = trainAxis(inputTraining_i, outputTraining_i(:,1), kernelFunctionX, standardizeX, opt.completeSearch, hoOpts);
        [yMdl, yParams] = trainAxis(inputTraining_i, outputTraining_i(:,2), kernelFunctionY, standardizeY, opt.completeSearch, hoOpts);
        [zMdl, zParams] = trainAxis(inputTraining_i, outputTraining_i(:,3), kernelFunctionZ, standardizeZ, opt.completeSearch, hoOpts);
        
        models(idx).x = xMdl;
        models(idx).y = yMdl;
        models(idx).z = zMdl;

        % Evaluate on test set
        if measureComputationalTime
            % Per-sample timing with tic/toc (avoid timeit in a loop)
            Ntest = size(inputTest,1);
            computationalTimes = zeros(Ntest,1);
            est = zeros(Ntest,3);
            for t = 1:Ntest
                f = @() estimatePositionUsingXyzMachineLearningBasedModels(xMdl, yMdl, zMdl, inputTest_i(t,:));
                est(t,:) = f();
                computationalTimes(t) = timeit(f)*1000;
            end
        else
            % Vectorized prediction (fast path)
            est = estimatePositionUsingXyzMachineLearningBasedModels(xMdl, yMdl, zMdl, inputTest);
            computationalTimes = NaN
        end

        err = computePositioningError(est, outputTest_i);

        % Fill results row
        rows_numeric{idx} =  [xParams.KernelScale xParams.Epsilon xParams.Standardize ...
            yParams.KernelScale yParams.Epsilon yParams.Standardize ...
            zParams.KernelScale zParams.Epsilon zParams.Standardize ...
            err.summary mean(computationalTimes), std(computationalTimes)];
        rows_string{idx}  = [string(xParams.KernelFunction), string(yParams.KernelFunction), string(zParams.KernelFunction)]; 

    end

    %% Convert cell rows -> numeric matrix -> table with canonical headers.
    rows_string = vertcat(rows_string{:});
    rows_numeric = cell2mat(rows_numeric);
        
    allResults = table(rows_string(:,1), rows_numeric(:,1), rows_numeric(:,2), rows_numeric(:,3), ...
        rows_string(:,2), rows_numeric(:,4), rows_numeric(:,5), rows_numeric(:,6), ...
        rows_string(:,3), rows_numeric(:,7), rows_numeric(:,8), rows_numeric(:,9), ...
        rows_numeric(:,10), rows_numeric(:,11), rows_numeric(:,12), rows_numeric(:,13), rows_numeric(:,14),...
        rows_numeric(:,15), rows_numeric(:,16),'VariableNames', defs.fingerprintingAlgorithms.svm.allResultsTableFields);

    %% Search for best results
    [~, bestIdx] = min(allResults.Mean_m);
    if ~isempty(bestIdx) && isfinite(bestIdx)

        % Best result table
        bestResult = allResults(bestIdx,end-6:end);

        % Package best parameters nicely
        bestParameters = allResults(bestIdx,1:end-7);

        % Best Model
        bestX = models(bestIdx).x;
        bestY = models(bestIdx).y;
        bestZ = models(bestIdx).z;
        bestModel = @(X) estimatePositionUsingXyzMachineLearningBasedModels(bestX, bestY, bestZ, X);

        % Error distribution for best model
        estBest = bestModel(inputTest);
        bestErrorDistribution = computePositioningError(estBest, outputTest);
    else
        bestResult = [];
        bestModel  = @(X) [];
        bestParameters = struct('x',[],'y',[],'z',[]);
        bestErrorDistribution = struct;
    end

catch ME
    disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

end % function

% -------------------------------------------------------------------------
% Local helpers
% -------------------------------------------------------------------------

function opt = setDefaultOptions(optIn)
    opt = struct( ...
        'completeSearch',            false, ...
        'allowXYZvariability',       true, ...
        'measureComputationalTime',  false, ...
        'kFolds',                    10, ...
        'maxTime',                   10, ...
        'maxObjectiveEvaluations',   30, ...
        'acquisitionFunctionName',   'expected-improvement-plus', ...
        'useParallel',               false, ...
        'rngSeed',                   1, ...
        'showPlots',                 false, ...
        'verbose',                   0);
    fn = fieldnames(optIn);
    for k = 1:numel(fn), opt.(fn{k}) = optIn.(fn{k}); end
end

function validateInputs(trainX, trainY, testX, testY)
    assert(ismatrix(trainX) && isnumeric(trainX), 'inputTraining must be a numeric matrix.');
    assert(ismatrix(testX)  && isnumeric(testX),  'inputTest must be a numeric matrix.');
    assert(size(trainX,2) == size(testX,2),       'Feature dimension mismatch between inputTraining and inputTest.');
    assert(size(trainY,2) == 3 && size(testY,2) == 3, 'outputTraining/outputTest must be N-by-3 [x y z].');
    assert(size(trainX,1) == size(trainY,1),      'inputTraining and outputTraining must have the same number of rows.');
    assert(size(testX,1)  == size(testY,1),       'inputTest and outputTest must have the same number of rows.');
end



function [mdl, p] = trainAxis(trainX, trainY, kernel, standardize, isCompleteSearch, hoOpts)
    % Decide which hyperparameters BO is allowed to tune
    if isCompleteSearch
        % Fix (KernelFunction, Standardize) externally; BO tunes the rest
        optHypers = {'BoxConstraint','Epsilon','KernelScale'};
        args = {'KernelFunction', char(kernel), 'Standardize', logical(standardize), ...
                'OptimizeHyperparameters', optHypers, ...
                'HyperparameterOptimizationOptions', hoOpts};
        [mdl] = fitrsvm(trainX, trainY, args{:});
    else
        % Let BO tune everything (including KernelFunction, Standardize)
        args = {'OptimizeHyperparameters', 'auto', ...
                'HyperparameterOptimizationOptions', hoOpts};
        [mdl] = fitrsvm(trainX, trainY, args{:});
    end
    p = getParamsFromModel(mdl);
end

function s = getParamsFromModel(mdl)
    % Robustly extract key hyperparameters from model
    s = struct('KernelFunction','', 'KernelScale',NaN, 'BoxConstraint',NaN, 'Epsilon',NaN, 'Standardize',false);

    % Kernel function name
    if isprop(mdl,'KernelFunction') && ~isempty(mdl.KernelFunction)
        s.KernelFunction = char(mdl.KernelFunction);
    elseif isprop(mdl,'KernelParameters') && isfield(mdl.KernelParameters,'Function')
        s.KernelFunction = char(mdl.KernelParameters.Function);
    end

    % Kernel scale (only meaningful for gaussian/RBF)
    if isprop(mdl,'KernelParameters') && isfield(mdl.KernelParameters,'Scale')
        s.KernelScale = mdl.KernelParameters.Scale;
    end

    % Epsilon (SVR)
    if isprop(mdl,'Epsilon')
        s.Epsilon = mdl.Epsilon;
    end

    % BoxConstraint (C). Some releases store per-observation constraints.
    if isprop(mdl,'BoxConstraints') && ~isempty(mdl.BoxConstraints)
        bc = mdl.BoxConstraints;
        s.BoxConstraint = isscalar(bc) * bc + (~isscalar(bc)) * median(bc);
    elseif isprop(mdl,'ModelParameters') && isfield(mdl.ModelParameters,'BoxConstraint')
        s.BoxConstraint = mdl.ModelParameters.BoxConstraint;
    end

    % Standardization flag
    if isprop(mdl,'IsStandardized')
        s.Standardize = logical(mdl.IsStandardized);
    else
        % Heuristic: if Mu/Sigma exist, model standardized predictors
        hasMu = isprop(mdl,'Mu') && ~isempty(mdl.Mu);
        hasSigma = isprop(mdl,'Sigma') && ~isempty(mdl.Sigma);
        s.Standardize = hasMu || hasSigma;
    end
end

function [mu, sd] = extractErrorSummary(errStruct)
    % Expect errStruct.summary = [meanError, stdError, ...]
    mu = NaN; sd = NaN;
    if isstruct(errStruct)
        if isfield(errStruct, 'summary') && numel(errStruct.summary) >= 2
            mu = errStruct.summary(1);
            sd = errStruct.summary(2);
            return;
        end
        % Fallback names often used
        if isfield(errStruct,'mean'), mu = errStruct.mean; end
        if isfield(errStruct,'std'),  sd = errStruct.std;  end
    end
end

function s = rowParamsToStruct(row, prefix)
    s = struct( ...
        'KernelFunction', row.(prefix+"Kernel"), ...
        'KernelScale',    row.(prefix+"KernelScale"), ...
        'BoxConstraint',  row.(prefix+"BoxConstraint"), ...
        'Epsilon',        row.(prefix+"Epsilon"), ...
        'Standardize',    row.(prefix+"Standardize"));
end
