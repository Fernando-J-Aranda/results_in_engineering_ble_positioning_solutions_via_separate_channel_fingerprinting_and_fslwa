% Recovered from MAIN.m dated 2026-12-02 and adapted to current hyphenated labels.
function analysis = localFitConfigurationAnalysis(T, logErrorOffset)
%LOCALFITCONFIGURATIONANALYSIS Fit the factorial LME and planned contrasts.
%
%   analysis = localFitConfigurationAnalysis(T, logErrorOffset) fits
%       log(error + logErrorOffset) ~ antenna*channelMode + algorithm
%                                    + (1|positionID)
%   using REML and effects coding. Every contrast is derived from this one
%   model. The algorithm term is averaged equally across the four methods.
%
%   The three competitor/FSLWA-SC tests form one Holm family. The separate
%   architecture-by-channel interaction test is not multiplicity-adjusted.
%   Ratios compare geometric means of shifted errors, not arithmetic means.
%   Confidence intervals are pointwise 95% t-Wald intervals on the log scale,
%   with Satterthwaite degrees of freedom, transformed to the ratio scale.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    % The input table must include all requested furniture campaigns.
    if isempty(T) || height(T) == 0
        error('MAIN:EmptyFurnitureData', 'No furniture observations were supplied.');
    end
    requiredVariables = {'error','antenna','channelMode','algorithm','positionID', ...
                         'configuration','sampleID','campaignID'};
    assert(all(ismember(requiredVariables,T.Properties.VariableNames)), ...
        'Furniture analysis table lacks one or more required variables.');
    if any(~isfinite(T.error) | T.error < 0)
        error('MAIN:InvalidFurnitureErrors','Furniture errors must be finite and nonnegative.');
    end
    validateattributes(logErrorOffset, {'numeric'}, {'scalar', 'real', 'finite', 'positive'}, mfilename, 'logErrorOffset');

    % Log error append to table
    T.logError = log(T.error + logErrorOffset);
    
    % Model definition and training (using Satterthwaite notation)
    model = fitlme(T, 'logError ~ antenna*channelMode + algorithm + (1|positionID)', 'FitMethod', 'REML', 'DummyVarCoding', 'effects');

    % --- Display model coefficientes ---
    disp(model.Coefficients);
    beta = fixedEffects(model);
    names = model.CoefficientNames;
    fprintf('\nFIXED EFFECTS\n');
    fprintf('---------------------------------------------\n');
    for i = 1:numel(beta)
       fprintf('%-40s = %+.8f\n', names{i}, beta(i));
    end

    % Extract the coefficients
    beta = fixedEffects(model);
    names = string(model.CoefficientNames);
    modelEquation = string(sprintf('log(e + %.5g) = %.8f', logErrorOffset, beta(1)));
    for i = 2:numel(beta)
       modelEquation = strcat(string(modelEquation),string(sprintf(' %+.8f * %s', beta(i), names(i))));
    end
    modelEquation = modelEquation + " + u_p + epsilon";
    % Display the complete equation
    disp('\nFITTED MODEL EQUATION\n');
    disp(modelEquation);

    % Extract the 130 estimated position random intercepts
    % Individual position random effects can be inspected with randomEffects(model).
    % Extract the covariance parameters
    [Psi, sigma2] = covarianceParameters(model);
    sigma2_p = Psi{1}(1,1);
    ICC = sigma2_p / (sigma2_p + sigma2);
    
    fprintf('\nVARIANCE COMPONENTS\n');
    fprintf('Position variance:      %.8f\n', sigma2_p);
    fprintf('Residual variance:      %.8f\n', sigma2);
    fprintf('Position standard dev.: %.8f\n', sqrt(sigma2_p));
    fprintf('Residual standard dev.: %.8f\n', sqrt(sigma2));
    fprintf('ICC:                    %.8f\n', ICC);

    % ---
    % Complete encoding matrix
    fixedDesign = full(designMatrix(model, 'Fixed'));
    if size(fixedDesign, 1) ~= height(T)
        error('MAIN:ExcludedStatisticalRows', 'The mixed model unexpectedly excluded observations. Check the analysis data.');
    end

    configurationNames = ["Monopoles-UC", "Monopoles-SC", "FSLWA-UC", "FSLWA-SC"];
    algorithmNames = unique(string(T.algorithm), "stable");
    if numel(algorithmNames) ~= 4
        error('MAIN:AlgorithmCount', ...
            'Expected four algorithms in the furniture dataset, found %d.', numel(algorithmNames));
    end
    configurationDesign = zeros(4, size(fixedDesign, 2));

    for typeId = 1:4
        algorithmDesign = zeros(4, size(fixedDesign, 2));
        for algorithmIdx = 1:4
            rows = string(T.configuration) == configurationNames(typeId) & ...
                string(T.algorithm) == algorithmNames(algorithmIdx);
            if ~any(rows)
                error('MAIN:MissingConfigurationAlgorithm', ...
                    'The analysis is missing %s observations for %s.', ...
                    char(algorithmNames(algorithmIdx)), char(configurationNames(typeId)));
            end
            cellDesign = unique(fixedDesign(rows, :), 'rows');
            if size(cellDesign, 1) ~= 1
                error('MAIN:UnexpectedFixedDesign', ...
                    'The fixed-effects design varies within a configuration/algorithm cell.');
            end
            algorithmDesign(algorithmIdx, :) = cellDesign;
        end
        configurationDesign(typeId, :) = mean(algorithmDesign, 1);
    end

    contrastLabels = [ ...
        "Monopoles-UC vs. FSLWA-SC"; ...
        "Monopoles-SC vs. FSLWA-SC"; ...
        "FSLWA-UC vs. FSLWA-SC"];
    contrasts = cell(3, 1);
    for contrastIdx = 1:3
        contrastVector = configurationDesign(contrastIdx, :) - configurationDesign(4, :);
        contrasts{contrastIdx} = localEvaluateConfigurationContrast( ...
            model, contrastVector, configurationNames(contrastIdx), ...
            contrastLabels(contrastIdx), true);
    end
    contrasts = vertcat(contrasts{:});
    contrasts.holmP = localHolmAdjustedP(contrasts.rawP);

    % Check that the selected campaigns form a complete matched design.
    expectedPerCell = numel(unique(T.sampleID));
    for c = configurationNames
        for a = algorithmNames(:).'
            nCell = sum(string(T.configuration) == c & string(T.algorithm) == a);
            if nCell ~= expectedPerCell
                error('MAIN:IncompleteFurnitureDesign', ...
                    'Found %d observations for %s / %s; expected %d.', ...
                    nCell, char(c), char(a), expectedPerCell);
            end
        end
    end

    % The ratio of SC benefits is (FSLWA-UC/FSLWA-SC)/(Monopoles-UC/Monopoles-SC).
    interactionVector = configurationDesign(3, :) - configurationDesign(4, :) - ...
        configurationDesign(1, :) + configurationDesign(2, :);
    interaction = localEvaluateConfigurationContrast(model, interactionVector, ...
        "interaction", "Architecture-by-channel interaction", false);

    analysis = struct;
    analysis.data = T;
    analysis.model = model;
    analysis.anova = anova(model, 'DFMethod', 'satterthwaite');
    analysis.contrasts = contrasts;
    analysis.interaction = interaction;
    analysis.configurationDesign = configurationDesign;
    analysis.configurationNames = configurationNames;
    analysis.logErrorOffset = logErrorOffset;
    analysis.campaignIds = unique(str2double(string(T.campaignID))).';
    analysis.sampleCount = numel(unique(T.sampleID));
    analysis.positionCount = numel(unique(T.positionID));
end

function result = localEvaluateConfigurationContrast(model, H, configuration, label, computeReduction)
%LOCALEVALUATECONFIGURATIONCONTRAST Estimate one contrast from a fitted LME.
%
%   H follows the coefficient order returned by designMatrix(model,'Fixed').
%   The one-degree-of-freedom F-test and its Satterthwaite denominator degrees
%   of freedom provide the corresponding two-sided t-Wald test and interval.
%   Percent reduction is 100*(1 - 1/R); it is not defined for the interaction.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    beta = fixedEffects(model);
    logRatio = H * beta;
    contrastVariance = H * model.CoefficientCovariance * H.';
    if ~isfinite(contrastVariance) || contrastVariance < -1e-12
        error('MAIN:InvalidContrastVariance', 'The estimated contrast variance is invalid.');
    end
    standardError = sqrt(max(contrastVariance, 0));
    [rawP, ~, numeratorDF, DF] = coefTest(model, H, 0, 'DFMethod', 'satterthwaite');
    if numeratorDF ~= 1 || isnan(DF) || DF <= 0 || ~isfinite(rawP)
        error('MAIN:InvalidContrastInference', ...
            'The planned contrast did not produce a valid one-degree-of-freedom test.');
    end

    criticalValue = tinv(0.975, DF);
    logLower = logRatio - criticalValue * standardError;
    logUpper = logRatio + criticalValue * standardError;
    ratio = exp(logRatio);
    ratioLower = exp(logLower);
    ratioUpper = exp(logUpper);

    reductionPercent = NaN;
    reductionLower = NaN;
    reductionUpper = NaN;
    if computeReduction
        reductionPercent = 100 * (1 - 1 / ratio);
        reductionLower = 100 * (1 - 1 / ratioLower);
        reductionUpper = 100 * (1 - 1 / ratioUpper);
    end

    holmP = NaN;
    result = table(configuration, label, logRatio, standardError, DF, ...
        ratio, ratioLower, ratioUpper, reductionPercent, reductionLower, ...
        reductionUpper, rawP, holmP);
end

function adjustedP = localHolmAdjustedP(rawP)
%LOCALHOLMADJUSTEDP Apply the Holm step-down correction to one test family.
%
%   adjustedP preserves the original order and shape of the input p-values.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    validateattributes(rawP, {'numeric'}, ...
        {'vector', 'real', 'finite', '>=', 0, '<=', 1}, mfilename, 'rawP');
    [sortedP, order] = sort(rawP(:));
    nTests = numel(sortedP);
    sortedAdjusted = min(1, cummax((nTests:-1:1).' .* sortedP));
    adjustedP = zeros(size(rawP));
    adjustedP(order) = sortedAdjusted;
end
