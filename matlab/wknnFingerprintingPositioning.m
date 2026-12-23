function predictedOutputs = wknnFingerprintingPositioning(testInput,trainingInput,trainingOutput,k,m,w)
%WKNNFINGERPRINTINGPOSITIONING Weighted k-NN fingerprinting localization (NaN-aware).
%
% Syntax:
%   Yhat = wknnFingerprintingPositioning(Xtest, Xtrain, Ytrain)
%   Yhat = wknnFingerprintingPositioning(Xtest, Xtrain, Ytrain, k)
%   Yhat = wknnFingerprintingPositioning(Xtest, Xtrain, Ytrain, k, m, w)
%
% Description:
%   Computes predicted outputs for each row of Xtest using Weighted k-Nearest
%   Neighbors over Xtrain -> Ytrain. Distances ignore coordinates that are NaN
%   in either vector (per-dimension masking). If a test row is all-NaN or has
%   no overlapping non-NaN dimensions with any training row, the corresponding
%   prediction is set to NaN.
%
% Inputs:
%   Xtest           [T x D] numeric   - Test feature matrix (rows are samples).
%   Xtrain          [N x D] numeric   - Training feature matrix.
%   Ytrain          [N x C] numeric   - Training targets (e.g., positions).
%   k               (scalar)          - #neighbors (default = 1).
%   m               (scalar)          - Distance metric ID (default = 1).
%   w               (scalar)          - Weight-function ID (default = 1).
%
% Outputs:
%   Yhat            [T x C] numeric   - Predicted outputs for each test sample.
%
% Notes:
%   • Distances are obtained via getDistanceMetricFunction(m).
%   • Weights are obtained via getWknnWeightFunction(w,k). If k == 1, uniform
%     weights are used.
%   • Many metrics (e.g., Bhattacharyya/Hellinger/Jensen–Shannon) assume
%     non-negative inputs (often probability vectors). Using them with arbitrary
%     real-valued features can produce NaNs/Inf; prefer Euclidean/Cityblock/etc.
%
% Performance tips:
%   • Use mink(dist, k) instead of a full sort to get top-k neighbors.
%   • The outer loop over test rows is parfor-friendly.
%
% See also: getDistanceMetricFunction, getWknnWeightFunction, mink
%
% Last check: 27/09/2025
% Fernando J. Aranda
%---------------------------------------------------------------------------------------

    try

        % ---- Defaults & validation
        narginchk(3,6);
        if nargin < 6 || isempty(w), w = 1; end
        if nargin < 5 || isempty(m), m = 1; end
        if nargin < 4 || isempty(k), k = 1; end
    
        validateattributes(testInput,     {'numeric'},{'2d','nonempty','real'});
        validateattributes(trainingInput, {'numeric'},{'2d','nonempty','real'});
        validateattributes(trainingOutput,{'numeric'},{'2d','nonempty','real'});
    
        assert(size(trainingInput,1) == size(trainingOutput,1), ...
            'trainingInput and trainingOutput must have the same number of rows.');
        assert(size(testInput,2) == size(trainingInput,2), ...
            'testInput and trainingInput must have the same number of columns.');
    
        N  = size(trainingInput,1);
        D  = size(trainingInput,2); %#ok<NASGU> (documentary; not strictly used)
        C  = size(trainingOutput,2);
        T  = size(testInput,1);
    
        k  = min(k, N); % allow using all samples
        predictedOutputs = nan(T, C, 'like', trainingOutput);
    
        % ---- Function handles
        metricFunction = getDistanceMetricFunction(m);
        weightFunction = getWknnWeightFunction(w, k);
    
        % ---- Main loop (parfor-friendly)
        for i = 1:T
            x = testInput(i,:);
            if all(isnan(x))
                continue; % remains NaN
            end
    
            dist = inf(N,1);
            maskX = ~isnan(x);
    
            % Compute NaN-aware distances row-wise
            for r = 1:N
                mask = maskX & ~isnan(trainingInput(r,:));
                if any(mask)
                    dist(r) = metricFunction(trainingInput(r,mask), x(mask));
                else
                     dist(r) = 10;
                end
            end
    
            % Select top-k finite distances
            finiteIdx = isfinite(dist);
            if ~any(finiteIdx)
                continue; % remains NaN
            end
            kval = min(k, sum(finiteIdx));
            [dk, localIdx] = mink(dist(finiteIdx), kval);
            rowIdx = find(finiteIdx);
            rowIdx = rowIdx(localIdx);
    
            % Compute weights (guard degeneracies)
            wts = weightFunction(dk(:));
            wts = wts(:);
            if ~any(isfinite(wts)) || sum(wts) == 0
                % Fallback: unweighted mean
                yhat = mean(trainingOutput(rowIdx,:), 1, 'omitnan');
            else
                wts = wts ./ sum(wts);
                yhat = wts' * trainingOutput(rowIdx,:);
            end
    
            predictedOutputs(i,:) = yhat;
        end

    catch ERROR
        showErrorMessage(ERROR);
    end
end

%-----------------------------------------------------------------------------------------%
%

function weightFunction = getWknnWeightFunction(weightFunctionId, k)
%GETWKNNWEIGHTFUNCTION Returns a weight function for the Wk-NN algorithm.
%
% Syntax:
%   weightFunction = getWknnWeightFunction(weightFunctionId, k)
%
% Description:
%   Returns a function handle that defines how distances are weighted for
%   the Weighted k-Nearest Neighbors (Wk-NN) algorithm. If k == 1, the function
%   returns a uniform weight function (all ones). Otherwise, the function is
%   selected based on weightFunctionId.
%
% Inputs:
%   weightFunctionId - Integer in the range [1, 8] that selects a predefined
%                      weight function.
%   k                - Number of neighbors. If k == 1, uniform weights are used.
%
% Outputs:
%   weightFunction - A function handle: @(distances) -> [1 x k] weights.
%
% Notes:
%   - The function uses a persistent cell array for efficient repeated calls.
%   - If an invalid weightFunctionId is provided, an error is raised.
%
% Example:
%   w = getWknnWeightFunction(2, 3);
%   weights = w([0.3 0.5 0.9]);  % returns inverse distance weights
%
% See also:
%   Wk-NN, weight_func_1, weight_func_2, ...
%
% Author:
%   Fernando J. Aranda, Universidad de Extremadura
%
% Date:
%   May 14, 2025
% ----------------------------------------------------------------------------

    persistent weightFunctions;

    % Define list of weight functions once
    if isempty(weightFunctions)
        weightFunctions = {
            @(d) ones(1, numel(d));        % 1 - Uniform
            @weight_func_1                % 2
            @weight_func_2                % 3
            @weight_func_3                % 4
            @weight_func_4                % 5
            @weight_func_5                % 6
            @weight_func_6                % 7
            @weight_func_7                % 8
        };
    end

    % Return uniform weights for k == 1 (shortcut)
    if k == 1
        weightFunction = @(distances) ones(1, numel(distances));
        return;
    end

    % Validate weightFunctionId
    if weightFunctionId < 1 || weightFunctionId > numel(weightFunctions)
        error("Invalid weight function ID: %d. Must be in range [1, %d].", ...
              weightFunctionId, numel(weightFunctions));
    end

    % Return selected function
    weightFunction = weightFunctions{weightFunctionId};
end

%---------------------------------------------------------------------------------------

function metricFunction = getDistanceMetricFunction(metricId)
%GETDISTANCEMETRICFUNCTION Returns a specified distance metric as a function handle.
%
% Syntax:
%   metricFunction = getDistanceMetricFunction(metricId)
%
% Description:
%   This function returns a function handle corresponding to one of the
%   predefined distance or similarity metrics used for vector comparison.
%   It uses a persistent list of function handles to optimize performance
%   by initializing the metric lookup table only once per session.
%
%   The metrics include standard distances such as Euclidean, Manhattan,
%   Chebyshev, as well as similarity-based metrics converted to distances.
%
% Inputs:
%   metricId - Integer scalar in the range [1, 50] specifying the metric index.
%              Each index corresponds to a different distance function:
%                1:  Euclidean
%                2:  City Block (Manhattan)
%                3:  Minkowski (with p = 3)
%                4:  Chebyshev
%                ... Please see below
%                50: Max Symmetric
%
% Outputs:
%   metricFunction - A function handle that computes the distance between two
%                    vectors: @(P, Q) -> scalar distance value.
%
% Notes:
%   - metricId = 3 corresponds to Minkowski distance with p = 3 and is wrapped
%     explicitly to include the parameter.
%   - If an invalid metricId is provided (not in 1–50), the function will throw
%     an error.
%   - The function uses `persistent` to store the metric list, improving
%     performance on repeated calls.
%
% Example:
%   f = getDistanceMetricFunction(1);   % Euclidean
%   d = f([1,2,3], [4,5,6]);            % Returns Euclidean distance
%
% See also:
%   distance_m1_euclidean, distance_m3_minkowski_generic
%
% Author:
%   Fernando J. Aranda, Universidad de Extremadura
%
% Date:
%   May 14, 2025
    persistent metricFunctions;

    if isempty(metricFunctions)
        metricFunctions = {
          @distance_m1_euclidean
          @distance_m2_city_block
          @distance_m4_Chebyshev
          @(P,Q) distance_m3_minkowski_generic(P,Q,3) % 3 (placeholder w/ p=3)
          @distance_m5_Sorense  
          @distance_m6_Gower
          @distance_m7_Soergel
          @distance_m8_Kulczynski
          @distance_m9_Canberra
          @distance_m10_Lorentzian
          @distance_m11_Intersection
          @distance_m12_Wave_Hedges
          @distance_m13_Czekanowski
          @distance_m14_Motyka
          @distance_m15_Kulczynski
          @distance_m16_Ruzicka
          @distance_m17_Taminoto
          @distance_m18_Inner_Product
          @distance_m19_Harmonic_Mean
          @distance_m20_Cosine
          @distance_m21_Kumar_Hassebrook
          @distance_m22_Jaccard
          @distance_m23_Jaccard
          @distance_m24_Fidelity
          @distance_m25_Bhattacharyya
          @distance_m26_Hellinger
          @distance_m27_Matusita
          @distance_m28_Square_Chord
          @distance_m29_Square_Euclidean
          @distance_m30_Pearson
          @distance_m31_Neyman
          @distance_m32_Squared_psi
          @distance_m33_Probabilistic_Symmetric_Psi
          @distance_m34_Divergence
          @distance_m35_Clark
          @distance_m36_Additive_Symmetric
          @distance_m37_Kullback_Leibler
          @distance_m38_Jeffreys
          @distance_m39_K_divergence
          @distance_m40_Topsoe
          @distance_m41_Jensen_Shannon
          @distance_m42_Jensen_Difference
          @distance_m43_Taneja
          @distance_m44_Kumar_Johnson
          @distance_m45_Avg
          @distance_m46_Vicis_Wave_Hedges
          @distance_m47_Vicis_Symmetric_Psi_Sq
          @distance_m48_Vicis_Symmetric_Psi_Sq_2
          @distance_m49_Vicis_Symmetric_Psi_Sq_3
          @distance_m50_max_Symmetric
          };
    end

    % Validate ID
    if metricId < 1 || metricId > numel(metricFunctions)
        error("Invalid metric ID: %d", metricId);
    end

    metricFunction = metricFunctions{metricId};

end

%------------------------------------------------------------------------------
%% DISTANCE METRIC FUNCTIONS

%% Minkowski Family
function d = distance_m1_euclidean(P, Q)
%DISTANCE_M1_EUCLIDEAN Computes the Euclidean (L2) distance between two vectors
    d = sqrt(sum((P - Q).^2));
end

function d = distance_m2_city_block(P, Q)
%DISTANCE_M2_CITY_BLOCK Computes the City Block (L1) distance
    d = sum(abs(P - Q));
end

function d = distance_m3_minkowski_generic(P, Q, p)
%DISTANCE_M3_MINKOWSKI_GENERIC Computes Minkowski distance for parameter p
%
% Inputs:
%   P, Q - vectors
%   p    - order of the norm (e.g., p=1 is L1, p=2 is L2)
%
% Output:
%   d    - distance between P and Q

    if nargin < 3
        p = 3; % default order
    end
    d = sum(abs(P - Q).^p)^(1/p);
end

function d = distance_m4_Chebyshev(P, Q)
%DISTANCE_M4_CHEBYSHEV Computes the Chebyshev (L∞) distance
    d = max(abs(P - Q));
end

%% L_1 family
function d = distance_m5_Sorense(P, Q)
%DISTANCE_M5_SORENSE Computes the Sorensen (Bray-Curtis) distance
    d = sum(abs(P - Q)) / sum(P + Q);
end

function d = distance_m6_Gower(P, Q)
%DISTANCE_M6_GOWER Computes the Gower distance (normalized L1)
    d = sum(abs(P - Q)) / length(P);
end

function d = distance_m7_Soergel(P, Q)
%DISTANCE_M7_SOERGEL Computes the Soergel distance
    d = sum(abs(P - Q)) / sum(max(P, Q));
end

function d = distance_m8_Kulczynski(P, Q)
%DISTANCE_M8_KULCZYNSKI Computes the Kulczynski distance
    d = sum(abs(P - Q)) / sum(min(P, Q));
end

function d = distance_m9_Canberra(P, Q)
%DISTANCE_M9_CANBERRA Computes the Canberra distance
%
%   d(P, Q) = sum( |P_i - Q_i| / (|P_i| + |Q_i|) )
%
% Note: dimensions where both P(i) and Q(i) are 0 are ignored.
    denom = abs(P) + abs(Q);
    numer = abs(P - Q);
    valid = denom > 0;
    d = sum(numer(valid) ./ denom(valid));
end

function d = distance_m10_Lorentzian(P, Q)
%DISTANCE_M10_LORENTZIAN Computes the Lorentzian distance
%
%   d(P, Q) = sum( log(1 + |P_i - Q_i|) )
    d = sum(log(1 + abs(P - Q)));
end

%% Intersection Family
function d = distance_m11_Intersection(P, Q)
%DISTANCE_M11_INTERSECTION Computes the histogram intersection distance
    d = 1 - sum(min(P, Q));
end

function d = distance_m12_Wave_Hedges(P, Q)
%DISTANCE_M12_WAVE_HEDGES Computes the Wave Hedges distance
    d = sum(1 - min(P, Q) ./ max(P, Q));
end

function d = distance_m13_Czekanowski(P, Q)
%DISTANCE_M13_CZEKANOWSKI Computes the Czekanowski distance (a.k.a. Sørensen-Dice)
    sim = 2 * sum(min(P, Q)) / sum(P + Q);
    d = 1 - sim;
end

function d = distance_m14_Motyka(P, Q)
%DISTANCE_M14_MOTYKA Computes the Motyka distance
    sim = sum(min(P, Q)) / sum(P + Q);
    d = 1 - sim;
end

function d = distance_m15_Kulczynski(P, Q)
%DISTANCE_M15_KULCZYNSKI Computes the Kulczynski-like variant distance
    sim = sum(min(P, Q)) / sum(abs(P - Q));
    d = 1 / sim;
end

function d = distance_m16_Ruzicka(P, Q)
%DISTANCE_M16_RUZICKA Computes the Ruzicka distance
    d = 1 - sum(min(P, Q)) / sum(max(P, Q));
end

function d = distance_m17_Taminoto(P, Q)
%DISTANCE_M17_TAMINOTO Computes the Tanimoto distance (set-theoretic Jaccard)
    d = sum(max(P, Q) - min(P, Q)) / sum(max(P, Q));
end

%% Inner Product Family

function d = distance_m18_Inner_Product(P, Q)
%DISTANCE_M18_INNER_PRODUCT Computes 1 - dot product
    d = 1 - sum(P .* Q);
end

function d = distance_m19_Harmonic_Mean(P, Q)
%DISTANCE_M19_HARMONIC_MEAN Computes 1 - harmonic mean of products
    d = 1 - 2 * sum((P .* Q) ./ (P + Q));
end

function d = distance_m20_Cosine(P, Q)
%DISTANCE_M20_COSINE Computes Cosine distance: 1 - cosine similarity
    numerator = sum(P .* Q);
    denominator = sqrt(sum(P.^2)) * sqrt(sum(Q.^2));
    if denominator == 0
        d = 1; % undefined, orthogonal or empty
    else
        d = 1 - numerator / denominator;
    end
end

function d = distance_m21_Kumar_Hassebrook(P, Q)
%DISTANCE_M21_KUMAR_HASSEBROOK Computes Kumar-Hassebrook distance
    numerator = sum(P .* Q);
    denominator = sum(P.^2) + sum(Q.^2) - numerator;
    d = 1 - numerator / denominator;
end

function d = distance_m22_Jaccard(P, Q)
%DISTANCE_M22_JACCARD Computes Jaccard (quadratic form) distance
    numerator = sum((P - Q).^2);
    denominator = sum(P.^2) + sum(Q.^2) - sum(P .* Q);
    d = numerator / denominator;
end

function d = distance_m23_Jaccard(P, Q)
%DISTANCE_M23_JACCARD Computes Jaccard distance (variant)
    numerator = sum((P - Q).^2);
    denominator = sum(P.^2) + sum(Q.^2);
    d = numerator / denominator;
end

%% Fidelity / Squared-Chord Family
function d = distance_m24_Fidelity(P, Q)
%DISTANCE_M24_FIDELITY Fidelity distance: 1 - sum(sqrt(P.*Q)).
    d = 1 - sum(sqrt(P .* Q));
end

function d = distance_m25_Bhattacharyya(P, Q)
%DISTANCE_M25_BHATTACHARYYA Bhattacharyya distance: -log(sum(sqrt(P.*Q)) + eps).
    d = -log(sum(sqrt(P .* Q)) + eps);  % add eps for numerical stability
end

function d = distance_m26_Hellinger(P, Q)
%DISTANCE_M26_HELLINGER Hellinger distance: sqrt(0.5*sum((sqrt(P) - sqrt(Q)).^2)).
    d = sqrt(0.5 * sum((sqrt(P) - sqrt(Q)).^2));
end

function d = distance_m27_Matusita(P, Q)
%DISTANCE_M27_MATUSITA Matusita distance: sqrt(2 - 2*sum(sqrt(P.*Q))).
    d = sqrt(2 - 2 * sum(sqrt(P .* Q)));
end

function d = distance_m28_Square_Chord(P, Q)
%DISTANCE_M28_SQUARE_CHORD Squared-chord distance: sum((sqrt(P) - sqrt(Q)).^2).
    d = sum((sqrt(P) - sqrt(Q)).^2);
end

%% Squared L₂ / ψ² Family
function d = distance_m29_Square_Euclidean(P, Q)
%DISTANCE_M29_SQUARE_EUCLIDEAN Squared Euclidean distance: sum((P - Q).^2).
    d = sum((P - Q).^2);
end

function d = distance_m30_Pearson(P, Q)
%DISTANCE_M30_PEARSON Pearson chi-square distance: sum((P - Q).^2 ./ (Q + eps)).
    d = sum(((P - Q).^2) ./ (Q + eps));  % Avoid divide-by-zero
end

function d = distance_m31_Neyman(P, Q)
%DISTANCE_M31_NEYMAN Neyman chi-square distance: sum((P - Q).^2 ./ (P + eps)).
    d = sum(((P - Q).^2) ./ (P + eps));
end

function d = distance_m32_Squared_psi(P, Q)
%DISTANCE_M32_SQUARED_PSI Squared psi distance: sum((P - Q).^2 ./ (P + Q + eps)).
    d = sum(((P - Q).^2) ./ (P + Q + eps));
end

function d = distance_m33_Probabilistic_Symmetric_Psi(P, Q)
%DISTANCE_M33_PROBABILISTIC_SYMMETRIC_PSI Probabilistic symmetric psi distance: 2*sum((P - Q).^2 ./ (P + Q + eps)).
    d = 2 * sum(((P - Q).^2) ./ (P + Q + eps));
end

function d = distance_m34_Divergence(P, Q)
%DISTANCE_M34_DIVERGENCE Divergence distance: 2*sum((P - Q).^2 ./ (P + Q + eps).^2).
    d = 2 * sum(((P - Q).^2) ./ ((P + Q + eps).^2));
end

function d = distance_m35_Clark(P, Q)
%DISTANCE_M35_CLARK Clark distance: sqrt(sum(((P - Q) ./ (P + Q + eps)).^2)).
    d = sqrt(sum(((P - Q) ./ (P + Q + eps)).^2));
end

function d = distance_m36_Additive_Symmetric(P, Q)
%DISTANCE_M36_ADDITIVE_SYMMETRIC Additive symmetric chi-square distance: sum((P - Q).^2 .* (P + Q) ./ (P .* Q + eps)).
    d = sum(((P - Q).^2 .* (P + Q)) ./ (P .* Q + eps));
end


%% Shannon’s Entropy Family

function d = distance_m37_Kullback_Leibler(P, Q)
%DISTANCE_M37_KULLBACK_LEIBLER Kullback-Leibler divergence sum(P.*log(P./Q)), with eps added to both inputs.
    P = P + eps; Q = Q + eps;
    d = sum(P .* log(P ./ Q));
end

function d = distance_m38_Jeffreys(P, Q)
%DISTANCE_M38_JEFFREYS Jeffreys (symmetric Kullback-Leibler) distance: sum((P - Q).*log(P./Q)).
    P = P + eps; Q = Q + eps;
    d = sum((P - Q) .* log(P ./ Q));
end

function d = distance_m39_K_divergence(P, Q)
%DISTANCE_M39_K_DIVERGENCE K divergence: sum(P.*log(2*P ./ (P + Q))).
    P = P + eps; Q = Q + eps;
    d = sum(P .* log((2 * P) ./ (P + Q)));
end

function d = distance_m40_Topsoe(P, Q)
%DISTANCE_M40_TOPSOE Topsoe distance: sum(P.*log(2*P./(P+Q)) + Q.*log(2*Q./(P+Q))).
    P = P + eps; Q = Q + eps;
    d = sum(P .* log((2 * P) ./ (P + Q)) + Q .* log((2 * Q) ./ (P + Q)));
end

function d = distance_m41_Jensen_Shannon(P, Q)
%DISTANCE_M41_JENSEN_SHANNON Jensen-Shannon distance: 0.5*KL(P||M) + 0.5*KL(Q||M), with M = (P + Q)/2.
    P = P + eps; Q = Q + eps;
    M = 0.5 * (P + Q);
    d = 0.5 * sum(P .* log(P ./ M)) + 0.5 * sum(Q .* log(Q ./ M));
end

function d = distance_m42_Jensen_Difference(P, Q)
%DISTANCE_M42_JENSEN_DIFFERENCE Jensen difference: sum(0.5*(P.*log(P) + Q.*log(Q)) - M.*log(M)), with M = (P + Q)/2.
    P = P + eps; Q = Q + eps;
    M = 0.5 * (P + Q);
    d = sum(0.5 * (P .* log(P) + Q .* log(Q)) - M .* log(M));
end

%% Combination Metrics (43–45)

function d = distance_m43_Taneja(P, Q)
%DISTANCE_M43_TANEJA Computes the Taneja distance
    xF = eps;
    d = sum(0.5 * (P + Q) .* log((P + Q) ./ (2 * sqrt(P .* Q) + xF)));
end

function d = distance_m44_Kumar_Johnson(P, Q)
%DISTANCE_M44_KUMAR_JOHNSON Computes the Kumar-Johnson distance
    auxFact = 1e-4;
    d = sum(((P.^2 - Q.^2).^2) ./ (2 * (P .* Q).^(3/2) + auxFact));
end

function d = distance_m45_Avg(P, Q)
%DISTANCE_M45_AVG Computes a mean-based difference metric
    d = 0.5 * (sum(P - Q) + max(P - Q));
end


%% Vicissitude Metrics (46–50)

function d = distance_m46_Vicis_Wave_Hedges(P, Q)
%DISTANCE_M46_VICIS_WAVE_HEDGES Computes a variant of Wave Hedges using min(P, Q)
    d = sum(abs(P - Q) ./ (min(P, Q) + eps));
end

function d = distance_m47_Vicis_Symmetric_Psi_Sq(P, Q)
%DISTANCE_M47_VICIS_SYMMETRIC_PSI_SQ Uses squared diff over squared min
    d = sum((P - Q).^2 ./ (min(P, Q).^2 + eps));
end

function d = distance_m48_Vicis_Symmetric_Psi_Sq_2(P, Q)
%DISTANCE_M48_VICIS_SYMMETRIC_PSI_SQ_2 Uses squared diff over min
    d = sum((P - Q).^2 ./ (min(P, Q) + eps));
end

function d = distance_m49_Vicis_Symmetric_Psi_Sq_3(P, Q)
%DISTANCE_M49_VICIS_SYMMETRIC_PSI_SQ_3 Uses squared diff over max
    d = sum((P - Q).^2 ./ (max(P, Q) + eps));
end

function d = distance_m50_max_Symmetric(P, Q)
%DISTANCE_M50_MAX_SYMMETRIC Maximum of two asymmetric χ²-like metrics
    chi1 = sum(((P - Q).^2) ./ (P + eps));
    chi2 = sum(((P - Q).^2) ./ (Q + eps));
    d = max(chi1, chi2);
end


%% Weight functions
function weight = weight_func_1(dist)
%WEIGHT_FUNC_1 Linear min-max weight (maxD - d)/(maxD - minD).
%   Returns ones when all distances are equal.
    maxD = max(dist); minD = min(dist);
    range = maxD - minD;
    if range <= 0 || ~isfinite(range)
        weight = ones(size(dist));
    else
        weight = (maxD - dist) ./ range;
    end
end
function weight = weight_func_2(dist)
%WEIGHT_FUNC_2 Linear min-max weight times (maxD + minD)/(maxD + d + eps).
%   Returns ones when all distances are equal.
    maxD = max(dist); minD = min(dist);
    range = maxD - minD;
    if range <= 0 || ~isfinite(range)
        weight = ones(size(dist));
    else
        weight = ((maxD - dist) ./ range) .* ((maxD + minD) ./ (maxD + dist + eps));
    end
end
function weight = weight_func_3(dist)
%WEIGHT_FUNC_3 Exponential weight exp(-d).
weight = exp(-dist);
end
function weight = weight_func_4(dist)
%WEIGHT_FUNC_4 Exponential weight exp(-2*d), written as exp(-d/0.5).
weight = exp(-dist/0.5);
end
function weight = weight_func_5(dist)
%WEIGHT_FUNC_5 Exponential weight exp(-3*d), written as exp(-d/(1/3)).
weight = exp(-dist/(1/3));
end
function weight = weight_func_6(dist)
%WEIGHT_FUNC_6 Exponential weight exp(-4*d), written as exp(-d/(1/4)).
weight = exp(-dist/(1/4));
end
function weight = weight_func_7(dist)
%WEIGHT_FUNC_7 Inverse-distance weight 1/(d + 0.01).
    weight = 1 ./ (dist + 1e-2);
end
