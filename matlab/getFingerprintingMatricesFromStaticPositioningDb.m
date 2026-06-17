function matrixDB = getFingerprintingMatricesFromStaticPositioningDb(db, flags)

  try
        % -------- Defaults ---------------------------------------------------------
        if nargin < 2, flags = struct; end
        if ~isfield(flags,'mode'),                         flags.mode = 1; end
        if ~isfield(flags,'getExperimentalDistributions'), flags.getExperimentalDistributions = false; end
        if ~isfield(flags,'getAllMatrices'),               flags.getAllMatrices = false; end
        if ~isfield(flags,'separateFrequencies'),          flags.separateFrequencies = false; end
        if ~isfield(flags,'applySimpleStructure'),         flags.applySimpleStructure = (nargin==1); end
        if ~isfield(flags,'SupressNanValues'),             flags.SupressNanValues = true; end
        if ~isfield(flags,'applyMethod'),                  flags.applyMethod = false; end 
        if ~isfield(flags,'extraFeatureMode'),             flags.extraFeatureMode = false; end 
        if ~isfield(flags,'matrixWithAllFrequencies'),     flags.matrixWithAllFrequencies = false; end 
        
        if isfield(flags,'measurementProcessingTechniqueId')
            measurementProcessingTechniqueId         = flags.measurementProcessingTechniqueId; 
            measurementProcessingTechniqueParameters = flags.measurementProcessingTechniqueParameters; 
        else
            measurementProcessingTechniqueId         = 1; % Mean by default
            measurementProcessingTechniqueParameters = nan;
        end

        if isfield(flags,'missingValueProcessingTechnique')
            missingValueProcessingTechnique = flags.missingValueProcessingTechnique; % [id, param]
        else
            missingValueProcessingTechnique = [3 0]; 
            % Default is using the minimum RSS in teh database
        end

        if isfield(flags,'dataRepresentationTechnique') % TODO
            dataRepresentationTechnique = flags.dataRepresentationTechnique; 
        else
            dataRepresentationTechnique = [1 NaN]; 
            % Default value means no change
        end
        
        if (flags.separateFrequencies)
            measurementProcessingTechniqueId = [measurementProcessingTechniqueId; 137; 138; 139];
            measurementProcessingTechniqueParameters = [1; 1; 1; 1];
        end

        % ---------------------------------------------------------------------------------------------
        if isfield(flags,'timeWindow')
            % replicate into vector if scalar
            if isscalar(flags.timeWindow), flags.timeWindow = [flags.timeWindow flags.timeWindow flags.timeWindow]; end
            timeWindow = flags.timeWindow(:)'; % seconds, indexed by dataSplitType
        else
            timeWindow = [NaN NaN NaN];
        end

        % -------- Basic normalization of variable names ----------------------------
        if ismember('coodinates_m', db.data.Properties.VariableNames)
            db.data.Properties.VariableNames{'coodinates_m'} = 'coordinates_m';
        end
        varNames = db.data.Properties.VariableNames;
        isRSS      = strcmpi(db.metadata.measurementType,"RSS");
        isMagnetic = strcmpi(db.metadata.measurementType,"MAGNETIC");

        % -------- Vectorized time-window index -------------------------------------
        if ~isnan(timeWindow(1))
            % Group by (fingerprintId, dataSplitType)
            [G, gFingerprint, gSplit] = findgroups(db.data.fingerprintId, db.data.dataSplitType);
            t0   = splitapply(@min, db.data.timestamp_ms, G);              % per-group min ts
            t0r  = t0(G);                                                  % map to rows
            ds   = db.data.dataSplitType;
            maxSplitIdx = max(ds);
            wndSec = zeros(1, max(max(3,maxSplitIdx), numel(timeWindow))); % safe indexing
            wndSec(1:numel(timeWindow)) = timeWindow;
            dt_ms = wndSec(ds) * 1000;                                     % per-row window in ms
            dt_ms(~isfinite(dt_ms)) = Inf;                                 % NaN means single bin
            db.data.timeWindowIdx = floor((db.data.timestamp_ms - t0r) ./ dt_ms') + 1;
            db.data.timeWindowIdx(~isfinite(db.data.timeWindowIdx)) = 0;   % when dt==Inf
        else
            db.data.timeWindowIdx = zeros(height(db.data),1);
        end

        % -------- Anchors (A x 1 or A x 2) ----------------------------------------
        if (isRSS)
            anchors = db.metadata.anchorIds;
             nAnchors = size(anchors,1);
            twoColAnchor = (size(anchors,2)==2);
        end

        % -------- Magnetic components ---------------------------
        if (isMagnetic)
            nAnchors = 3;
            twoColAnchor = false;
        end

        % -------- Target x split combinations actually present ---------------------
        [targetGrid, splitGrid] = ndgrid(unique(db.data.targetId(:)), unique(db.data.dataSplitType(:))');
        allComb  = [targetGrid(:) splitGrid(:)];
        summaryTable = [];

        % --------- Processing techniques for distribution and missing values
        nProcessingTechniques    = size(measurementProcessingTechniqueId,1);
        nMissingValuesTechniques = size(missingValueProcessingTechnique,1);

        % ---------- Available targets
        availableTargets = unique(db.data.targetId);

        matrixDB = struct;

        % Main loop
        for row = 1:size(allComb,1)

            % Filter current target and split type
            targetId   = allComb(row,1);
            targetIdx  = find(availableTargets == targetId);
            splitType  = allComb(row,2);
            rowsMask   = (db.data.targetId==targetId) & (db.data.dataSplitType==splitType);
            dataF1     = db.data(rowsMask, :);

            if ~isempty(dataF1)
                % --------------------- RSS Data --------------------------------------------------------------------------------------------- 
                if isRSS
                    % ---- existing measurement combinations (orientation, RP, campaign, sample, timeWindow)
                    combVars = {'orientation_angle','referencePointId','campaignId','fingerprintId','timeWindowIdx'};
                    existingVars            = combVars(ismember(combVars, dataF1.Properties.VariableNames));
                    measurementCombinations = unique(dataF1(:,existingVars), 'rows');
                    nFingerprints           = height(measurementCombinations);
    
                    % Prealloc
                    featureMatrix   = NaN(nFingerprints, nAnchors, nProcessingTechniques,nMissingValuesTechniques);
                    referenceMatrix = NaN(nFingerprints, 9);
                    if (flags.getExperimentalDistributions)
                       histogramMatrix = NaN(nFingerprints,nAnchors,size(flags.histogramEdges,2)-1,size(flags.histogramProcessingTechnique,1));
                    end
    
                    % Anchor key helper
                    if twoColAnchor
                        anchorKeyRef = uint64(anchors(:,1))*uint64(1e6) + uint64(anchors(:,2));
                    else
                        anchorKeyRef = anchors(:);
                    end
    
                    % ---- iterate only over existing fingerprints
                    for r = 1:nFingerprints
                        
                        % Filter rows for this combination (vectorized)
                        mask = true(height(dataF1),1);
                        for v = 1:numel(existingVars)
                            col = existingVars{v};
                            mask = mask & (dataF1.(col)==measurementCombinations.(col)(r));
                        end
                        dataF2 = dataF1(mask,:);
    
                        % Coordinates & reference block
                        if ismember('coordinates_m', varNames) && strcmpi(db.metadata.coordinates_units,'m')
                            coords = unique(dataF2.coordinates_m, 'rows', 'stable');
                            if isempty(coords), coords = [NaN NaN NaN]; end
                        elseif ismember('coordinates_dgr', varNames) && strcmpi(db.metadata.coordinates_units,'dgr')
                            coords = unique(dataF2.coordinates_dgr, 'rows', 'stable');
                            if isempty(coords), coords = [NaN NaN]; end
                            coords = [coords 0]; % add z=0
                        else
                            coords = [NaN NaN NaN];
                        end
    
                        % reference: [x y z orient refPt camp sample tMin tMax]
                        oang  = getFirstOrNaN(measurementCombinations, 'orientation_angle', r);
                        rpid  = getFirstOrNaN(measurementCombinations, 'referencePointId', r);
                        camp  = getFirstOrNaN(measurementCombinations, 'campaignId', r);
                        samp  = getFirstOrNaN(measurementCombinations, 'sampleId', r);
                        tmin  = min(dataF2.timestamp_ms);
                        tmax  = max(dataF2.timestamp_ms);
                        referenceMatrix(r,:) = [coords(1,1:3) oang rpid camp samp tmin tmax];
    
                        % ---- group by anchor inside dataF2 ----
                        if twoColAnchor
                            anchorKeyData = uint64(dataF2.anchorId(:,1))*uint64(1e6) + uint64(dataF2.anchorId(:,2));
                        else
                            anchorKeyData = dataF2.anchorId(:,1);
                        end
                        [G, key] = findgroups(anchorKeyData);
             
    
                        % map present anchors to positions in reference list
                        [isPresent, posInRef] = ismember(key, anchorKeyRef);
                        presentGroups = find(isPresent).'; % iterate only those we care about
    
                        % Channel availability?
                        hasChannel = ismember('bleFrequencyChannelId', dataF2.Properties.VariableNames);
    
                        % Compute features per present anchor
                        for g = presentGroups
                            % --- inside: for g = presentGroups
                            aIdx   = posInRef(g);
                            rows_g = (G == g);
                            vals = dataF2.rss_dBm(rows_g);
                        
                            % SAFELY fetch channel column only if it exists
                            hasChannel = ismember('bleFrequencyChannelId', dataF2.Properties.VariableNames);
                            if hasChannel
                                ch = dataF2.bleFrequencyChannelId(rows_g);
                            else
                                % supply NaNs when channel information is absent
                                ch = NaN(sum(rows_g),1,'like',vals);
                            end
    
                            if (flags.extraFeatureMode)
                                vals = dataF2.(flags.extraFeature); 
                                vals = vals(rows_g);
                            end
                        
                            % Measurement process
                            for f = 1:nProcessingTechniques
                                if (~isempty(vals))
                                    featureMatrix(r,aIdx,f,1) = measurementDataProcessing(vals, measurementProcessingTechniqueId(f), measurementProcessingTechniqueParameters(f,:), ch);
                                else
                                    featureMatrix(r,aIdx,f,1) = nan;
                                end
                            end
    
                            % Histogram Matrix
                            if flags.getExperimentalDistributions
                                for histIdx = 1:1:size(flags.histogramProcessingTechnique,1)
                                    [~, smoothedCounts] = smoothHistogram(vals, flags.histogramEdges, flags.histogramProcessingTechnique(histIdx,1), flags.histogramProcessingTechnique(histIdx,2));
                                    histogramMatrix(r,aIdx,:,histIdx) = smoothedCounts;
                                end
                            end 
                        end % Anchords
                    end % Fingerprints
                    % Missing or default values handle
                    if (any(isnan(featureMatrix(:,:,:,1)), 'all'))
                        for missingValueProcessingTechniqueIdx = 1:1:nMissingValuesTechniques                    
                            featureMatrix(:,:,:,missingValueProcessingTechniqueIdx) = applyMissingDataProcessingTechnique(featureMatrix(:,:,:,1),db,missingValueProcessingTechnique(missingValueProcessingTechniqueIdx,:));
                        end
                    end
                end

                % --------------------- Magnetic Data --------------------------------------------------------------------------------------------- 
                if (isMagnetic)
                    % ---- existing measurement combinations (orientation, RP, campaign, sample, timeWindow)
                    combVars = {'orientation_angle','referencePointId','campaignId','fingerprintId','timeWindowIdx'};
                    existingVars            = combVars(ismember(combVars, dataF1.Properties.VariableNames));
                    measurementCombinations = unique(dataF1(:,existingVars), 'rows');
                    nFingerprints           = height(measurementCombinations);
    
                    % Prealloc
                    featureMatrix   = NaN(nFingerprints, 3, nProcessingTechniques,nMissingValuesTechniques);
                    referenceMatrix = NaN(nFingerprints, 9);
  
                    % ---- iterate only over existing fingerprints
                    for r = 1:nFingerprints
                        
                        % Filter rows for this combination (vectorized)
                        mask = true(height(dataF1),1);
                        for v = 1:numel(existingVars)
                            col = existingVars{v};
                            mask = mask & (dataF1.(col)==measurementCombinations.(col)(r));
                        end
                        dataF2 = dataF1(mask,:);
    
                        % Coordinates & reference block
                        if ismember('coordinates_m', varNames) && strcmpi(db.metadata.coordinates_units,'m')
                            coords = unique(dataF2.coordinates_m, 'rows', 'stable');
                            if isempty(coords), coords = [NaN NaN NaN]; end
                        elseif ismember('coordinates_dgr', varNames) && strcmpi(db.metadata.coordinates_units,'dgr')
                            coords = unique(dataF2.coordinates_dgr, 'rows', 'stable');
                            if isempty(coords), coords = [NaN NaN]; end
                            coords = [coords 0]; % add z=0
                        else
                            coords = [NaN NaN NaN];
                        end
    
                        % reference: [x y z orient refPt camp sample tMin tMax]
                        oang  = getFirstOrNaN(measurementCombinations, 'orientation_angle', r);
                        rpid  = getFirstOrNaN(measurementCombinations, 'referencePointId', r);
                        camp  = getFirstOrNaN(measurementCombinations, 'campaignId', r);
                        samp  = getFirstOrNaN(measurementCombinations, 'sampleId', r);
                        tmin  = min(dataF2.timestamp_ms);
                        tmax  = max(dataF2.timestamp_ms);
                        referenceMatrix(r,:) = [coords(1,1:3) oang rpid camp samp tmin tmax];

                        % Compute features per present anchor
                        for fieldComponentsIdx = 1:1:3
                            vals = dataF2.magneticField_mT(:,fieldComponentsIdx);
                            
                            % Measurement process
                            for f = 1:nProcessingTechniques
                                if (~isempty(vals))
                                    featureMatrix(r,fieldComponentsIdx,f,1) = measurementDataProcessing(vals, measurementProcessingTechniqueId(f,1), measurementProcessingTechniqueId(f,2));
                                else
                                    featureMatrix(r,fieldComponentsIdx,f,1) = nan;
                                end
                            end

                        end % Components
                    end % Fingerprints
                end
                % --------------------------------------------------------------------------------------------------

                % ---------- Store --------------------------------------------------------------
                tIdx = targetIdx;
                matrixDB.target(tIdx).targetIdx = tIdx;
                matrixDB.target(tIdx).dbType(splitType).featureMatrix   = featureMatrix;
                matrixDB.target(tIdx).dbType(splitType).referenceMatrix = referenceMatrix;
                if flags.getExperimentalDistributions
                    matrixDB.target(tIdx).dbType(splitType).histogramMatrix = histogramMatrix;
                    matrixDB.histogramEdges = flags.histogramEdges;
                end

                summaryTable = [summaryTable; targetId splitType height(dataF1) nAnchors nFingerprints];

            else
                tIdx = targetIdx;
                matrixDB.target(tIdx).targetIdx = tIdx;
                matrixDB.target(tIdx).dbType(splitType).featureMatrix   = [];
                matrixDB.target(tIdx).dbType(splitType).referenceMatrix = [NaN NaN NaN];
                summaryTable = [summaryTable; targetId splitType 0 nAnchors 0];
            end
            
            if (flags.separateFrequencies)
                matrixDB.target(tIdx).dbType(splitType).featureMatrix = reshape(permute(cat(3, featureMatrix(:,:,1),  featureMatrix(:,:,2), ...
                 featureMatrix(:,:,3)), [1 3 2]), size(featureMatrix(:,:,1),1), []);
            end

        end

        matrixDB.summaryTable = summaryTable;

        % -------- Simplified structure (optional) ----------------------------------
        if flags.applySimpleStructure
            newMatrixDb = struct;
            splitTrain = 1;  % keep your original convention
            splitTest  = 3;
            for tIdx = 1:numel(db.metadata.targetIds)
                newMatrixDb.target(tIdx).inputTraining  = safeGet(matrixDB, tIdx, splitTrain, 'featureMatrix', 1:size(featureMatrix,2));
                newMatrixDb.target(tIdx).inputTest      = safeGet(matrixDB, tIdx, splitTest,  'featureMatrix', 1:size(featureMatrix,2));
                newMatrixDb.target(tIdx).outputTraining = safeGet(matrixDB, tIdx, splitTrain, 'referenceMatrix', 1:3);
                newMatrixDb.target(tIdx).outputTest     = safeGet(matrixDB, tIdx, splitTest,  'referenceMatrix', 1:3);
            end
            newMatrixDb.summaryTable = summaryTable;
            matrixDB = newMatrixDb;
        end
     
    catch ME
        % Keep your hook; consider rethrow(ME) for debugging
        showErrorMessage(ME);
    end
end

%% Aux functions
% ---- tiny helpers ------------------------------------------------------------
function v = getFirstOrNaN(T, name, row)
    if ismember(name, T.Properties.VariableNames)
        v = T.(name)(row);
    else
        v = NaN;
    end
end

function out = safeGet(mdb, tIdx, splitIdx, fieldName, cols)
    out = [];
    if isfield(mdb,'target') && numel(mdb.target)>=tIdx ...
            && numel(mdb.target(tIdx).dbType)>=splitIdx ...
            && isfield(mdb.target(tIdx).dbType(splitIdx), fieldName)
        M = mdb.target(tIdx).dbType(splitIdx).(fieldName);
        if ~isempty(M)
            if ndims(M)==3
                out = M(:,:,1);  % first feature by default
            else
                out = M(:,cols);
            end
        end
    end
end



function rowNaNVector = checkAllNaNRows(M)
    rowNaNVector = all(isnan(M), 2);
end

function [binCenters, histValues] = smoothHistogram(data, edges, method, windowSize)
% SMOOTHHISTOGRAM Compute or smooth a probability-normalized histogram.
%
%   [binCenters, histValues] = smoothHistogram(data, edges)
%       -> returns raw normalized histogram (probabilities).
%
%   [binCenters, histValues] = smoothHistogram(data, edges, method, windowSize)
%       -> applies smoothing according to method code:
%          1 = raw histogram (default)
%          2 = movmean
%          3 = gaussian
%          4 = sgolay
%
%   Inputs:
%       data       - vector of values
%       edges      - vector of histogram bin edges
%       method     - integer code (default = 1)
%       windowSize - smoothing window (default = 5 if method > 1)
%
%   Outputs:
%       binCenters - centers of histogram bins
%       histValues - probability-normalized histogram values
%
%   Example:
%       data = randn(1000,1);
%       edges = -4:0.2:4;
%
%       % Raw histogram
%       [c, h] = smoothHistogram(data, edges, 1);
%
%       % Gaussian-smoothed histogram
%       [c, h] = smoothHistogram(data, edges, 3, 7);

    % Compute normalized histogram (probabilities)

    try

    counts = histcounts(data, edges, 'Normalization', 'probability');
    binCenters = (edges(1:end-1) + edges(2:end)) / 2;

    % Default = raw histogram
    if nargin < 3 || isempty(method)
        method = 1;
    end
    if nargin < 4 || isempty(windowSize)
        windowSize = 5;
    end

    % Apply method
    switch method
        case 1 % raw histogram
            histValues = counts;

        case 2 % movmean
            histValues = movmean(counts, windowSize);

        case 3 % gaussian
            g = gausswin(windowSize);
            g = g / sum(g);
            histValues = conv(counts, g, 'same');

        case 4 % sgolay
            histValues = sgolayfilt(counts, 2, windowSize);

        otherwise
            error('Unknown method code: use 1=raw, 2=movmean, 3=gaussian, 4=sgolay');
    end

    catch ERROR
        showErrorMessage(ERROR);
    end
end
