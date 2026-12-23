function foldId = createKFoldGroups(nSamples, kFolds, rngSeed)
%CREATEKFOLDGROUPS Assign samples randomly to approximately equal folds.
%
%   foldId = createKFoldGroups(nSamples, kFolds)
%   foldId = createKFoldGroups(nSamples, kFolds, rngSeed)
%
%   Returns an nSamples-by-1 vector of fold IDs. Extra samples are assigned
%   to the first folds. Omitting rngSeed, or passing [], uses the current
%   random-number generator. A nonempty seed temporarily uses the twister
%   generator and restores the caller's random state when the function exits.
%   The two-argument form preserves the original Wk-NN fold-generation logic.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if nargin < 3
        rngSeed = [];
    end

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
