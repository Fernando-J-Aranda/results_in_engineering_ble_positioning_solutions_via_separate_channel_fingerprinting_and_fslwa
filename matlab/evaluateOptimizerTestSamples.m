function [predictions, sampleTimes_s] = evaluateOptimizerTestSamples( ...
        predictFcn, inputTest, measureTestTime)
%EVALUATEOPTIMIZERTESTSAMPLES Predict test rows and optionally time each sample.
%
%   [predictions, sampleTimes_s] = evaluateOptimizerTestSamples( ...
%       predictFcn, inputTest, measureTestTime)
%
%   Record predictions with one vectorized call, independently of timing.
%   If enabled, benchmark one query at a time using timeit through the shared
%   benchmarkOptimizerStage helper. sampleTimes_s is an Ntest-by-1 vector
%   whose entries are per-query median durations in seconds, in input order.
%   Its mean and standard deviation describe variation across test samples,
%   not variation across timeit's internal repetitions.
%   If disabled, return an Ntest-by-1 NaN vector without calling timeit.
%   Preparing each query row and computing positioning errors are not timed.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    predictions = predictFcn(inputTest);
    nTest = size(inputTest, 1);
    sampleTimes_s = nan(nTest, 1);

    if measureTestTime
        for sampleIdx = 1:nTest
            query = inputTest(sampleIdx, :);
            queryFcn = @() predictFcn(query);
            sampleTimes_s(sampleIdx) = benchmarkOptimizerStage(queryFcn, 1);
        end
    end
end
