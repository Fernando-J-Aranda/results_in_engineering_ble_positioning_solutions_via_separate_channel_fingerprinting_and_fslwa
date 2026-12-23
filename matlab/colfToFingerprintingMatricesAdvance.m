function matrixDB = colfToFingerprintingMatricesAdvance(db, flags)
% COLFTOFINGERPRINTINGMATRICESADVANCE Convert a COLF database into matrix notation.
%   This optional legacy converter is not called by MAIN.
%   Its anchor initialization is currently commented out. See CHANGELOG.md
%   for this known issue and its additional missing dependencies.
%
%
%   matrixDB = colfToFingerprintingMatrices(db) converts a database
%   following the Canonical Observation-Level Format (COLF) into the
%   standard matrix-based representation used in fingerprinting-based
%   positioning. In this representation, each row corresponds to one
%   fingerprint/acquisition and each column corresponds to one anchor,
%   transmitter, or observable component.
%
%   matrixDB = colfToFingerprintingMatrices(db, flags) allows the conversion
%   process to be configured using the fields of the structure flags.
%
%   The function supports RSS-based and magnetic-field-based datasets. The
%   type of observable is selected from db.metadata.measurementType.
%
%   Input
%   -----
%   db : struct
%       COLF database structure. The structure must contain at least:
%
%           db.data
%               Table containing the observation-level data.
%
%           db.metadata.measurementType
%               Type of observable. Supported values include:
%                   "RSS"
%                   "MAGNETIC"
%
%       For RSS datasets, db.metadata.anchorIds is also required to define
%       the anchors/transmitters associated with the columns of the
%       resulting feature matrices.
%
%   flags : struct, optional
%       Structure with configuration parameters. If omitted, default values
%       are used.
%
%       flags.mode
%           Processing mode identifier. Default: 1.
%
%       flags.getExperimentalDistributions
%           If true, the function also computes histogram-based experimental
%           distributions for each fingerprint-anchor pair. Default: false.
%
%       flags.histogramEdges
%           Histogram bin edges used when getExperimentalDistributions is
%           true.
%
%       flags.histogramProcessingTechnique
%           Matrix defining the histogram smoothing techniques. Each row
%           contains the smoothing method identifier and its parameter.
%
%       flags.getAllMatrices
%           Reserved flag for returning additional matrices. Default: false.
%
%       flags.separateFrequencies
%           If true, BLE frequency/channel-specific features are generated
%           using additional processing techniques and concatenated in the
%           output feature matrix. Default: false.
%
%       flags.applySimpleStructure
%           If true, the output is simplified into training and test input
%           and output matrices. If flags is not provided, this option is
%           enabled by default. Otherwise, default: false.
%
%       flags.SupressNanValues
%           Flag related to NaN suppression. Default: true.
%           Note: this name is preserved for compatibility with the current
%           implementation, although "suppressNanValues" would be the
%           preferred spelling.
%
%       flags.applyMethod
%           Reserved flag for additional processing methods. Default: false.
%
%       flags.extraFeatureMode
%           If true, the function uses an alternative observable field
%           specified by flags.extraFeature instead of the default RSS
%           observable. Default: false.
%
%       flags.extraFeature
%           Name of the field in db.data used as the feature when
%           extraFeatureMode is true.
%
%       flags.matrixWithAllFrequencies
%           Reserved flag for matrix representations including all
%           frequencies. Default: false.
%
%       flags.measurementProcessingTechniqueId
%           Identifier or vector of identifiers defining how the observations
%           associated with the same fingerprint-anchor pair are aggregated.
%           If not provided, the default technique is 1, corresponding to the
%           mean value.
%
%       flags.measurementProcessingTechniqueParameters
%           Parameters associated with each measurement processing technique.
%
%       flags.missingValueProcessingTechnique
%           Matrix defining how missing fingerprint-anchor values are
%           handled. Each row contains a missing-value processing technique
%           identifier and its parameter. Default: [3 0], which corresponds
%           to replacing missing values using the minimum RSS value according
%           to the current implementation.
%
%       flags.dataRepresentationTechnique
%           Reserved parameter for additional data representation techniques.
%           Default: [1 NaN], meaning no change.
%
%       flags.timeWindow
%           Time-window duration in seconds. If scalar, the same value is
%           applied to all data split types. If it is a vector, each element
%           is associated with a different dataSplitType. When this field is
%           not provided, all observations within each fingerprint are
%           assigned to the same time-window index.
%
%   Output
%   ------
%   matrixDB : struct
%       Matrix-based representation of the COLF database.
%
%       In the complete output structure:
%
%           matrixDB.target(tIdx).targetIdx
%               Index of the current target.
%
%           matrixDB.target(tIdx).dbType(splitType).featureMatrix
%               Feature matrix associated with the selected target and data
%               split type.
%
%               For RSS datasets, the default size is:
%
%                   nFingerprints x nAnchors x nProcessingTechniques x nMissingValueTechniques
%
%               For magnetic datasets, the default size is:
%
%                   nFingerprints x 3 x nProcessingTechniques x nMissingValueTechniques
%
%               where the three columns correspond to the magnetic-field
%               components.
%
%           matrixDB.target(tIdx).dbType(splitType).referenceMatrix
%               Reference information associated with each fingerprint.
%               Each row has the following structure:
%
%                   [x_m y_m z_m orientation_angle referencePointId ...
%                    campaignId sampleId timestampMin_ms timestampMax_ms]
%
%           matrixDB.target(tIdx).dbType(splitType).histogramMatrix
%               Histogram-based experimental distributions, only generated
%               when flags.getExperimentalDistributions is true.
%
%           matrixDB.histogramEdges
%               Histogram edges used to generate histogramMatrix.
%
%           matrixDB.summaryTable
%               Summary matrix with one row per target and data split type:
%
%                   [targetId dataSplitType nObservations nAnchors nFingerprints]
%
%       If flags.applySimpleStructure is true, the output structure is
%       simplified to:
%
%           matrixDB.target(tIdx).inputTraining
%           matrixDB.target(tIdx).inputTest
%           matrixDB.target(tIdx).outputTraining
%           matrixDB.target(tIdx).outputTest
%           matrixDB.summaryTable
%
%       In this simplified representation, dataSplitType = 1 is assumed to
%       correspond to training data and dataSplitType = 3 to test data.
%
%   Processing description
%   ----------------------
%   The function first initializes missing configuration flags and normalizes
%   some variable names. If a time window is specified, a timeWindowIdx field
%   is created in db.data by grouping observations according to fingerprintId
%   and dataSplitType.
%
%   The function then iterates over all available combinations of targetId
%   and dataSplitType. For each combination, observations are grouped into
%   fingerprints/acquisitions using the available grouping variables:
%
%       orientation_angle
%       referencePointId
%       campaignId
%       fingerprintId
%       timeWindowIdx
%
%   For RSS datasets, observations are additionally grouped by anchorId. The
%   values associated with the same fingerprint-anchor pair are reduced to a
%   single feature value using measurementDataProcessing.
%
%   For magnetic datasets, the three magnetic-field components are processed
%   independently and stored as the three columns of the feature matrix.
%
%   Missing values in the feature matrix are handled using
%   applyMissingDataProcessingTechnique according to
%   flags.missingValueProcessingTechnique.
%
%   Notes
%   -----
%   The COLF is an observation-level format, where each row represents a
%   single observation. This function transforms that record-oriented
%   structure into the matrix notation commonly used in fingerprinting-based
%   positioning, where each row represents a fingerprint/acquisition and
%   each column represents an anchor, transmitter, or observable component.
%
%   Required external functions
%   ---------------------------
%   This function calls the following external helper functions:
%
%       measurementDataProcessing
%       applyMissingDataProcessingTechnique
%       showErrorMessage
%
%   The auxiliary functions getFirstOrNaN, safeGet, checkAllNaNRows, and
%   smoothHistogram are included locally in this file.
%
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Universidad de Extremadura
%
%   Author: Fernando J. Aranda

  try
        % -------- Defaults ---------------------------------------------------------
        if nargin < 2, flags = struct; end
        if ~isfield(flags,'mode'),                         flags.mode = 1; end
        if ~isfield(flags,'getExperimentalDistributions'), flags.getExperimentalDistributions = false; end
        if ~isfield(flags,'getAllMatrices'),               flags.getAllMatrices = false; end
        if ~isfield(flags,'separateFrequencies'),          flags.separateFrequencies  = false; end
        if ~isfield(flags,'applySimpleStructure'),         flags.applySimpleStructure = (nargin==1); end
        if ~isfield(flags,'SupressNanValues'),             flags.SupressNanValues     = true; end
        if ~isfield(flags,'applyMethod'),                  flags.applyMethod = false; end 
        if ~isfield(flags,'extraFeatureMode'),             flags.extraFeatureMode = false; end 
        if ~isfield(flags,'matrixWithAllFrequencies'),     flags.matrixWithAllFrequencies = false; end 
        
        % ------ Measurement processing Technique ----------------------------
        if isfield(flags,'measurementProcessingTechniqueId')
            measurementProcessingTechniqueId         = flags.measurementProcessingTechniqueId; 
            measurementProcessingTechniqueParameters = flags.measurementProcessingTechniqueParameters; 
        else
            measurementProcessingTechniqueId         = 1; % Mean by default
            measurementProcessingTechniqueParameters = nan;
        end

        % ------ Missing value processing Technique --------------------------
        if isfield(flags,'missingValueProcessingTechnique')
            missingValueProcessingTechnique = flags.missingValueProcessingTechnique; % [id, param]
        else
            missingValueProcessingTechnique = [3 0]; 
            % Default is using the minimum RSS in the database
        end

        % ------ Separate frequencies  --------------------------
        if (flags.separateFrequencies)
            measurementProcessingTechniqueId = [measurementProcessingTechniqueId; 137; 138; 139];
            measurementProcessingTechniqueParameters = [1; 1; 1; 1];
        end

        % -------- Basic normalization of variable names ----------------------------
        if ismember('coodinates_m', db.data.Properties.VariableNames)
            db.data.Properties.VariableNames{'coodinates_m'} = 'coordinates_m';
        end
        varNames = db.data.Properties.VariableNames;
        isRSS      = strcmpi(db.metadata.measurementType,"RSS");
        isMagnetic = strcmpi(db.metadata.measurementType,"MAGNETIC");

         % -------------Time window --------------------------------------------------------------
        if isfield(flags,'timeWindow')
            % replicate into vector if scalar
            if isscalar(flags.timeWindow), flags.timeWindow = [flags.timeWindow flags.timeWindow flags.timeWindow]; end
            timeWindow = flags.timeWindow(:)'; % seconds, indexed by dataSplitType
        else
            timeWindow = [NaN NaN NaN];
        end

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
        %{
         In the case of RSS the number of anchors can be modified taken
            into account the following:
            - number of slots per transmitter/Receiver
            - number of frequencies 
        if (isRSS)
            anchors = db.metadata.anchorIds;
            nAnchors = size(anchors,1);
            twoColAnchor = (size(anchors,2)==2);
        end
        %}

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
    
                        end % Anchords
                    end % Fingerprints
                    % Missing or default values handle
                    if (any(isnan(featureMatrix(:,:,:,1)), 'all'))
                        for missingValueProcessingTechniqueIdx = 1:1:nMissingValuesTechniques                    
                            featureMatrix(:,:,:,missingValueProcessingTechniqueIdx) = applyMissingDataProcessingTechnique(featureMatrix(:,:,:,1),db,missingValueProcessingTechnique(missingValueProcessingTechniqueIdx,:));
                        end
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
%GETFIRSTORNAN Return T.(name)(row) when the table T has a variable called name; otherwise NaN.
    if ismember(name, T.Properties.VariableNames)
        v = T.(name)(row);
    else
        v = NaN;
    end
end

function out = safeGet(mdb, tIdx, splitIdx, fieldName, cols)
%SAFEGET Read a fingerprint matrix from mdb.target(tIdx).dbType(splitIdx).(fieldName).
%   Returns [] when an index or the field is missing or empty. A 3-D array returns
%   its first page; otherwise the columns cols are returned.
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

