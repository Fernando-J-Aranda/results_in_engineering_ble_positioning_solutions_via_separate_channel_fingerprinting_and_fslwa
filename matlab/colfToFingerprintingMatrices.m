function matrixDB = colfToFingerprintingMatrices(db, flags)
% COLFTOFINGERPRINTINGMATRICES Convert a COLF database into matrix notation.
%
%   matrixDB = colfToFingerprintingMatrices(db) converts a database
%
%
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Universidad de Extremadura
%
%   Author: Fernando J. Aranda

  try
        % -------- Defaults ---------------------------------------------------------
        if nargin < 2, flags = struct; end
        if ~isfield(flags,'mode'),                         flags.mode = 1; end
        if ~isfield(flags,'separateFrequencies'),          flags.separateFrequencies  = false; end
        if ~isfield(flags,'applySimpleStructure'),         flags.applySimpleStructure = (nargin==1); end
        if ~isfield(flags,'SupressNanValues'),             flags.SupressNanValues     = true; end
        
        if ~isfield(flags,'applyMethod'),                  flags.applyMethod = false; end 
        if ~isfield(flags,'extraFeatureMode'),             flags.extraFeatureMode = false; end 
        if ~isfield(flags,'matrixWithAllFrequencies'),     flags.matrixWithAllFrequencies = false; end 
        
        % ------ Measurement processing Technique ----------------------------
        measurementProcessingTechniqueId         = 1; % Mean by default
        measurementProcessingTechniqueParameters = nan;

        % ------ Missing value processing Technique --------------------------
        missingValueProcessingTechnique = [3 0];  % Default is using the minimum RSS in teh database

        % -------- Target x split combinations available ---------------------
        [targetGrid, splitGrid] = ndgrid(unique(db.data.targetId(:)), unique(db.data.dataSplitType(:))');
        allComb  = [targetGrid(:) splitGrid(:)];
        summaryTable = [];

        % ---- Spatial reference combinations   ---------------------------------------
        combVars = {'orientation_angle','referencePointId','campaignId','fingerprintId','timeWindowIdx'};
        existingVars            = combVars(ismember(combVars, dataF1.Properties.VariableNames));
        measurementCombinations = unique(dataF1(:,existingVars), 'rows');
        nFingerprints           = height(measurementCombinations);

        % ---- Create anchor list (source of information) ---------------
        if (flags.separateFrequencies)
            combVars                = {'anchorId','bleFrequencyChannelId'};
            existingVars            = combVars(ismember(combVars, db.data.Properties.VariableNames));
            anchorCombinations      = unique(db.data(:,existingVars), 'rows');
            nAnchors                = height(anchorCombinations);
        else
            combVars                = {'anchorId'};
            existingVars            = combVars(ismember(combVars, db.data.Properties.VariableNames));
            anchorCombinations      = unique(db.data(:,existingVars), 'rows');
            nAnchors                = height(anchorCombinations);
        end

        matrixDB = struct;

        % =====================================================================================
        % NESTED LOOPS
        % ====================================================================================

        % ======================================================
        % LOOP 1 - Target split (from db.data -> dataF1)
        for row = 1:size(allComb,1)

            % Filter current target and split type
            targetId   = allComb(row,1);
            targetIdx  = find(availableTargets == targetId);
            splitType  = allComb(row,2);
            bool       = boolean((db.data.targetId == targetId) & (db.data.dataSplitType == splitType));
            dataF1     = db.data(bool, :);

            if ~isempty(dataF1)

                % Prealloc
                featureMatrix   = NaN(nFingerprints, nAnchors);
                referenceMatrix = NaN(nFingerprints, 3);

                % ======================================================
                % Loop 2: Spatial references (from db.data -> dataF2)
                for r = 1:nFingerprints
                    
                    % Filter rows for this combination (vectorized)
                    mask = true(height(dataF1),1);
                    for v = 1:numel(existingVars)
                        col = existingVars{v};
                        mask = mask & (dataF1.(col)==measurementCombinations.(col)(r));
                    end
                    dataF2 = dataF1(mask,:);

                    % Coordinates & reference block
                    coords = unique(dataF2.coordinates_m, 'rows', 'stable');
                    if isempty(coords), coords = [NaN NaN NaN]; end

                    % reference: [x y z ]
                    referenceMatrix(r,:) = [coords(1,1:3) ];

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

                    % Loop 3 - Anchors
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

                    end % Anchords
                end % Fingerprints
                % Missing or default values handle

                if (any(isnan(featureMatrix(:,:,:,1)), 'all'))
                    for missingValueProcessingTechniqueIdx = 1:1:nMissingValuesTechniques                    
                        featureMatrix(:,:,:,missingValueProcessingTechniqueIdx) = applyMissingDataProcessingTechnique(featureMatrix(:,:,:,1),db,missingValueProcessingTechnique(missingValueProcessingTechniqueIdx,:));
                    end
                end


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

% ===================================================================================================
% Auxiliar functions
% ===================================================================================================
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

