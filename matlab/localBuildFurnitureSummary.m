% Recovered from MAIN.m dated 2026-12-02 and adapted to current hyphenated labels.
function summary = localBuildFurnitureSummary(analysis)
%LOCALBUILDFURNITURESUMMARY Combine raw-error summaries and LME contrasts.
%
%   Descriptive statistics pool the original error observations over the
%   four algorithms and selected furniture campaigns. Model ratios compare
%   geometric means of shifted errors and use FSLWA-SC as the reference.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    configuration = ["FSLWA-SC"; "FSLWA-UC"; "Monopoles-SC"; "Monopoles-UC"];
    label = ["FSLWA-SC"; "FSLWA-UC"; "Monopoles-SC"; "Monopoles-UC"];
    nErrors = zeros(4, 1);
    meanError = NaN(4, 1);
    sdError = NaN(4, 1);
    medianError = NaN(4, 1);
    p90Error = NaN(4, 1);
    ratio = NaN(4, 1);
    ratioLower = NaN(4, 1);
    ratioUpper = NaN(4, 1);
    reductionPercent = NaN(4, 1);
    rawP = NaN(4, 1);
    holmP = NaN(4, 1);

    for typeId = 1:4
        errors = analysis.data.error(string(analysis.data.configuration) == configuration(typeId));
        nErrors(typeId) = numel(errors);
        if nErrors(typeId) == 0
            error('MAIN:EmptyFurnitureConfiguration', ...
                'No furniture errors were found for %s.',char(configuration(typeId)));
        end
        meanError(typeId) = mean(errors);
        sdError(typeId) = std(errors);
        medianError(typeId) = median(errors);
        p90Error(typeId) = prctile(errors, 90);

        if typeId == 1
            ratio(typeId) = 1;
        else
            row = find(string(analysis.contrasts.configuration) == configuration(typeId));
            if numel(row) ~= 1
                error('MAIN:MissingFurnitureContrast', ...
                    'A unique planned contrast was not found for %s.', char(configuration(typeId)));
            end
            ratio(typeId) = analysis.contrasts.ratio(row);
            ratioLower(typeId) = analysis.contrasts.ratioLower(row);
            ratioUpper(typeId) = analysis.contrasts.ratioUpper(row);
            reductionPercent(typeId) = analysis.contrasts.reductionPercent(row);
            rawP(typeId) = analysis.contrasts.rawP(row);
            holmP(typeId) = analysis.contrasts.holmP(row);
        end
    end

    summary = table(configuration, label, nErrors, meanError, sdError, medianError, ...
        p90Error, ratio, ratioLower, ratioUpper, reductionPercent, rawP, holmP);
end
