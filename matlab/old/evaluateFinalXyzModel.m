function [estimations, computationalTimes] = evaluateFinalXyzModel( xModel, yModel, zModel, inputTest, measureComputationalTime)
%EVALUATEFINALXYZMODEL Evaluate three coordinate models with optional timing.
%
%   [estimations, computationalTimes] = evaluateFinalXyzModel( ...
%       xModel, yModel, zModel, inputTest, measureComputationalTime)
%
%   Returns nTest-by-3 predictions and nTest-by-1 execution times. When timing
%   is disabled, the time vector contains NaN. When enabled, timeit repeatedly
%   evaluates each test row before a separate call records its prediction.
%   Shared implementation of the original GPR and NN final evaluators.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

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
