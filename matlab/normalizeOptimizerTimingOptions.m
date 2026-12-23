function flags = normalizeOptimizerTimingOptions(options)
%NORMALIZEOPTIMIZERTIMINGOPTIONS Normalize three independent timing switches.
%
%   flags = normalizeOptimizerTimingOptions(options)
%
%   The following scalar logical or numeric 0/1 fields default to false:
%       measureHyperparameterSelectionTime
%       measureFinalTrainingTime
%       measureTestTime
%
%   If measureTestTime is absent or empty, the legacy measureComputationalTime
%   field is used instead. An explicit measureTestTime value takes precedence.
%   Empty fields use their defaults. No other optimization options are changed.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if nargin < 1 || isempty(options)
        options = struct();
    end
    if ~isstruct(options) || ~isscalar(options)
        error('normalizeOptimizerTimingOptions:InvalidOptions', ...
            'optimizationOptions must be a scalar structure.');
    end

    flags.measureHyperparameterSelectionTime = readTimingFlag( ...
        options, 'measureHyperparameterSelectionTime', false);
    flags.measureFinalTrainingTime = readTimingFlag( ...
        options, 'measureFinalTrainingTime', false);

    if isfield(options, 'measureTestTime') && ~isempty(options.measureTestTime)
        flags.measureTestTime = readTimingFlag(options, 'measureTestTime', false);
    else
        flags.measureTestTime = readTimingFlag(options, 'measureComputationalTime', false);
    end
end


function value = readTimingFlag(options, name, defaultValue)
%READTIMINGFLAG Read a scalar timing flag and reject ambiguous values.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    value = defaultValue;
    if isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end

    if ~((islogical(value) || isnumeric(value)) && isreal(value) && ...
            isscalar(value) && isfinite(value) && ismember(value, [0, 1]))
        error('normalizeOptimizerTimingOptions:InvalidFlag', ...
            'optimizationOptions.%s must be a scalar logical or numeric 0/1.', name);
    end
    value = logical(value);
end
