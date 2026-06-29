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
        if ~isfield(flags,'separateFrequencies'),          flags.separateFrequencies  = false; end
        
        % -------- Target x split combinations available ---------------------
        %{
            TODO: Check, it is better to compute it individually for each
            case.
     
        %}
        combVars                 = {'targetId','dataSplitType'};
        existingVars             = combVars(ismember(combVars, db.data.Properties.VariableNames));
        targetSplitGrid          = unique(db.data(:,existingVars), 'rows');
        nTargetSplitCombinations = size(targetSplitGrid,1);
        
        % ---- Spatial reference combinations ---------------------------------------
        combVars = {'orientation_angle','referencePointId','campaignId'};
        existingVars  = combVars(ismember(combVars, db.data.Properties.VariableNames));
        referenceGrid = unique(db.data(:,existingVars), 'rows');
        nReference    = height(referenceGrid);

        % ---- Create anchor list (source of information) ---------------
        %{
            Here the set of "anchors/Receivers" is different if we
            considered channel sepration or unified channel.
        %}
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
        summaryTable = [];

        % =====================================================================================
        % NESTED LOOPS
        % ====================================================================================
        %{
            All fingerprinting matrices are created in this nested loops.
            - Loop 1: Target and split combination: for each iteration a
            set of feature and reference matrices is created.
            - Loop 2: Spatial references. This loops runs over all
            different time/space references considered.
            - Loop 3: Anchors/receivers.
            
            Each nested loops has a filtered data: dataF1, dataF2, dataF3
            with data selected for the particular case. Since they are
            nested dataF3 is include in dataF2 which is included in dataF1.
    
        %}

        % ======================================================
        % LOOP 1 - Target split (from db.data -> dataF1)
        for targetSplitIdx = 1:1:nTargetSplitCombinations

            % Filter current target and split type
            targetId  = targetSplitGrid.targetId(targetSplitIdx);
            splitType = targetSplitGrid.dataSplitType(targetSplitIdx);
            bool      = boolean((db.data.targetId == targetId) & (db.data.dataSplitType == splitType));
            dataF1    = db.data(bool, :);

            if ~isempty(dataF1)

                % Prealloc
                
                combVars = {'orientation_angle','referencePointId','campaignId'};
                existingVars    = combVars(ismember(combVars, dataF1.Properties.VariableNames));
                referenceGrid   = unique(dataF1(:,existingVars), 'rows');
                nReference      = height(referenceGrid);
                featureMatrix   = NaN(nReference, nAnchors);
                referenceMatrix = NaN(nReference, 4);

                % ======================================================
                % Loop 2: Spatial references (from db.data -> dataF2)
                for referenceIdx = 1:1:nReference
                    
                    bool = boolean((dataF1.orientation_angle == referenceGrid.orientation_angle(referenceIdx)) & ...
                                   (dataF1.referencePointId == referenceGrid.referencePointId(referenceIdx)) & ...
                                   (dataF1.campaignId == referenceGrid.campaignId(referenceIdx)));
                    dataF2 = dataF1(bool,:);

                    % Coordinates [x y z ]
                    coords     = unique(dataF2.coordinates_m, 'rows', 'stable');
                    campaignId = unique(dataF2.campaignId);
                    if isempty(coords), coords = [NaN NaN NaN campaignId]; end
                    referenceMatrix(referenceIdx,:)       = [coords(1,1:3) campaignId];

                    % ======================================================
                    % Loop 3 - Anchors
                    for anchorIdx = 1:1:nAnchors
                    
                        if (flags.separateFrequencies)
                            bool = boolean((dataF2.anchorId == anchorCombinations.anchorId(anchorIdx)) & ...
                                   (dataF2.bleFrequencyChannelId == anchorCombinations.bleFrequencyChannelId(anchorIdx)));
                        else
                            bool = boolean(dataF2.anchorId == anchorCombinations.anchorId(anchorIdx));
                        end
                        dataF3 = dataF2(bool,:);

                        % Only used in the measurement time evolution
                        % analysis
                        if (isfield(flags,"nSamplesForTesting"))
                            [~, idx] = sort(dataF3.timestamp_ms, 'ascend');    % T.MyVar is the variable to sort by
                            dataF3 = dataF3(idx, :);    
                            dataF3 = dataF3(1:1:flags.nSamplesForTesting,:);
                        end
                    
                        if (~isempty(dataF3.rss_dBm))
                            featureMatrix(referenceIdx,anchorIdx) = mean(dataF3.rss_dBm);
                        else
                            featureMatrix(referenceIdx,anchorIdx) = nan;
                        end

                    end % Anchords
                end % Fingerprints

                % Missing or default values handle
                if (any(isnan(featureMatrix), 'all'))
                    for missingValueProcessingTechniqueIdx = 1:1:nMissingValuesTechniques                    
                        featureMatrix(:,:) = min(db.data.rss_dBm);
                    end
                end

                % ---------- Store --------------------------------------------------------------
                matrixDB.target(targetId).targetIdx = targetId;
                matrixDB.target(targetId).dbType(splitType).featureMatrix   = featureMatrix;
                matrixDB.target(targetId).dbType(splitType).referenceMatrix = referenceMatrix;
                summaryTable = [summaryTable; targetId splitType height(dataF1) nAnchors nReference];

            else

                % No data case
                matrixDB.target(targetId).targetIdx = targetId;
                matrixDB.target(targetId).dbType(splitType).featureMatrix   = [];
                matrixDB.target(targetId).dbType(splitType).referenceMatrix = [NaN NaN NaN];
                summaryTable = [summaryTable; targetId splitType 0 nAnchors 0];
            end
       end

        % ======================================================
        % END NESTED LOOPS
        % ======================================================

        matrixDB.summaryTable = summaryTable;
     
    catch ME
        disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end
end

% ===================================================================================================
% Auxiliar functions
% ===================================================================================================
function v = getFirstOrNaN(T, name, targetSplitIdx)
    if ismember(name, T.Properties.VariableNames)
        v = T.(name)(targetSplitIdx);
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

