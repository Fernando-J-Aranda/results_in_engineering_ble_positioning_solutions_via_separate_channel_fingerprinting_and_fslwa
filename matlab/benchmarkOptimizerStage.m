function elapsed_s = benchmarkOptimizerStage(stageFcn, numOutputs)
%BENCHMARKOPTIMIZERSTAGE Measure one isolated stage with timeit.
%
%   elapsed_s = benchmarkOptimizerStage(stageFcn, numOutputs)
%
%   stageFcn is a zero-input function handle. numOutputs defaults to 1.
%   timeit repeats the stage and returns its median duration in seconds.
%   The stage must not call timeit or another benchmarkOptimizerStage.
%
%   Restore the client's random number generator state on completion or error.
%   This does not reset each repetition or restore parallel workers' streams.
%   The stage should apply its own configured seed when reproducibility is
%   required. Benchmarked outputs are discarded; callers retain their normal
%   execution results. Call this helper only when the relevant flag is enabled.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if nargin < 2
        numOutputs = 1;
    end
    validateattributes(stageFcn, {'function_handle'}, {'scalar'}, mfilename, 'stageFcn');
    validateattributes(numOutputs, {'numeric'}, ...
        {'scalar', 'real', 'finite', 'integer', 'nonnegative'}, mfilename, 'numOutputs');

    rngState = rng;
    restoreRng = onCleanup(@() rng(rngState)); %#ok<NASGU>
    elapsed_s = timeit(stageFcn, numOutputs);
end
