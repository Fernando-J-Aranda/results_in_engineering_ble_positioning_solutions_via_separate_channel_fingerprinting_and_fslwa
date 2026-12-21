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
%   Both GPR and NN call this function. This preserves actual name resolution
%   in the original MAIN, where NN also used this maxTime-based helper.
%   The unused trainingTime-based NN helper remains local to the NN file.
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
