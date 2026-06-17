function db = standardizeColfDb(db)
% STANDARDIZECOLFDB Complete and standardize a COLF database structure.
%
%   db = standardizeColfDb(db) takes a MATLAB structure following the
%   Canonical Observation-Level Format (COLF) and completes its internal
%   representation. The function identifies missing fields, assigns default
%   values when required, prepares transmitter/receiver identifiers, and
%   generates the hierarchical identifiers used to organize observations,
%   measurement windows, and fingerprints/acquisitions.
%
%   The input structure is expected to contain, at least, a table named
%   db.data. Each row in db.data represents one observation, i.e., one
%   individual recorded datum together with its associated labels, contextual
%   information, and metadata.
%
%   Input
%   -----
%   db : struct
%       MATLAB structure following the COLF representation, but not
%       necessarily fully completed or standardized.
%
%   Output
%   ------
%   db : struct
%       Same MATLAB structure after completing missing fields, preparing
%       transmitter/receiver information, and assigning standardized
%       identifiers.
%
%   Main operations
%   ---------------
%   1) Complete missing or empty fields.
%
%      If required COLF fields are not present in db.data, they are created
%      automatically when possible. For example, if measurementId and
%      fingerprintId are not provided, they are inferred from the available
%      information. In this default assignment, observations associated with
%      the same relevant acquisition conditions are grouped into the same
%      measurement window or fingerprint/acquisition, depending on the
%      available receiver, transmitter, position, orientation, and timing
%      information.
%
%   2) Prepare transmitter and receiver identifiers.
%
%      The function identifies the role of transmitters and receivers
%      depending on whether the system is active or passive. It also prepares
%      internal maps to account for transmitters or receivers with multiple
%      slots, channels, antennas, or equivalent sub-identifiers.
%
%   3) Assign hierarchical identifiers.
%
%      The function assigns or completes the following identifiers:
%
%         observationId   - Identifier of each individual observation.
%         measurementId   - Identifier of each measurement window.
%         fingerprintId   - Identifier of each fingerprint/acquisition.
%         campaignId      - Identifier of the acquisition campaign.
%         experimentId    - Identifier of the experiment or dataset subset.
%
%      If campaignId or experimentId are not provided, a default value of 1
%      is assigned to all rows.
%
%   Common fields in db.data
%   ------------------------
%      observationId
%      measurementId
%      fingerprintId
%      campaignId
%      experimentId
%      sampleId
%      timestamp_ms
%      receiverId
%      transmitterId
%      targetId
%      anchorId
%      dataSplitType
%      receiverNames
%      transmitterNames
%      coordinates_m
%      orientation_deg
%      longitude_deg
%      latitude_deg
%
%   Notes
%   -----
%   The COLF follows an observation-level, record-oriented structure. Each
%   row represents a single observation. Several observations can belong to
%   the same measurement window, and several measurement windows can belong
%   to the same fingerprint/acquisition.
%
%   Author: Fernando J. Aranda (fer@unex.es)
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Universidad de Extremadura
%   Last check: 17/06/2026

    try

        % ========================================================================================
        % Missing Fieds
        % ========================================================================================
        %{
            A

        %}

        % The sensors table may or may not include some fields.
        if ~ismember('orientation_angle', db.data.Properties.VariableNames)
           db.data.orientation_angle = zeros(size(db.data,1),1);
        end

        if ~ismember('campaignId', db.data.Properties.VariableNames)
           db.data.campaignId = zeros(size(db.data,1),1);
        end

        if ~ismember('sampleId', db.data.Properties.VariableNames)
           db.data.sampleId = zeros(size(db.data,1),1);
        end

        if ~ismember('timestamp_ms', db.data.Properties.VariableNames)
           db.data.timestamp_ms = zeros(size(db.data,1),1);
        end

        if ~ismember('receiverId', db.data.Properties.VariableNames)
           db.data.receiverId = ones(size(db.data,1),1);
        end

        if ~ismember('dataSplitType', db.data.Properties.VariableNames)
           db.data.dataSplitType = ones(size(db.data,1),1);
        end

        if (strcmp(db.metadata.measurementType,'RSS'))
            if (~isfield(db.metadata,"transmitterNames"))
                db.metadata.transmitterNames = compose("Transmitter-%d", 1:1:size(unique(db.data.transmitterId,'rows'),1));
            end
        end

        if (~isfield(db.metadata,"receiverNames"))
            db.metadata.receiverNames = compose("Receiver-%d", 1:1:size(unique(db.data.receiverId,'rows'),1));
        end

        if (~isfield(db.metadata,"coordinates_m") && isfield(db.metadata,"longitude_dgr") && isfield(db.metadata,"latitude_dgr"))
            db.data.coordinates_dgr = [db.data.longitude_dgr db.data.latitude_dgr];
            db.metadata.coordinates_units = "dgr";
        else
            db.metadata.coordinates_units = "m";
        end

        if ~ismember('referencePointId', db.data.Properties.VariableNames)
           db.data.referencePointId = zeros(size(db.data,1),1)*nan;
        end

        % Database labes
        aux = split(db.metadata.dbName,"_");
        db.metadata.datasourceTag = strcat(aux(1)," ",aux(2));
        db.metadata.labelForTable = strcat(db.metadata.datasourceTag," ",db.metadata.subseTag);

        % Sort rows
        db.data = sortrows(db.data, {'referencePointId','dataSplitType','timestamp_ms'}, {'ascend','ascend','ascend'});
        % ========================================================================================
        


        % ========================================================================================
        % Transmitters and receivers - Targets and Anchors
        % ========================================================================================
        if (strcmp(db.metadata.measurementType,'RSS'))

            % Transmitters and receivers with slots
            %{
                In case of having datasets with multiple transmissions slots I think it is better to ahve two lists. 
                One with 2 IDs and another with just one. The correspondence between them is kept in the metadata  I
            %}
            if (size(db.data.transmitterId,2) == 2)
               [uniqueTransmitterIds b] =  unique(db.data.transmitterId,'rows');
               newTransmitterId = zeros(size(db.data.transmitterId,1),1);
               idMapForSlots = zeros(size(uniqueTransmitterIds,1),3);
               for idx = 1:1:size(uniqueTransmitterIds,1)
                    bool = boolean((db.data.transmitterId(:,1) == uniqueTransmitterIds(idx,1)).*(db.data.transmitterId(:,2) == uniqueTransmitterIds(idx,2)));
                    newTransmitterId(bool) = idx;
                    idMapForSlots(idx,:) = [idx uniqueTransmitterIds(idx,1) uniqueTransmitterIds(idx,2)];
               end 
               db.data.transmitterId = newTransmitterId;
               db.metadata.uniqueTransmitterIdToTransmitterAndSlotId = array2table(idMapForSlots, 'VariableNames', {'uniqueId','transmitterId','slotId'});
               db.metadata.hasTransmitterSlots = true;
            else
                db.metadata.hasTransmitterSlots = true;
            end

            db.metadata.receiverIds    = unique(db.data.receiverId,'rows');
            db.metadata.transmitterIds = unique(db.data.transmitterId,'rows');
            if (strcmp(db.metadata.positioningType,"active"))
                db.data.targetId        = db.data.receiverId;
                db.data.anchorId        = db.data.transmitterId;  
                db.metadata.targetNames = db.metadata.receiverNames; 
                db.metadata.anchorNames = db.metadata.transmitterNames; 
            else
                db.data.anchorId         = db.data.receiverId;
                db.data.targetId         = db.data.transmitterId;
                db.metadata.targetNames  = db.metadata.transmitterNames; 
                db.metadata.anchordNames = db.metadata.receiverNames; 
            end
            db.metadata.anchorIds = unique(db.data.anchorId,'rows');
            db.metadata.targetIds = unique(db.data.targetId,'rows');
        else
            db.metadata.receiverIds    = unique(db.data.receiverId,'rows');
            db.data.Properties.VariableNames{'receiverId'}    = 'targetId';
            db.metadata.targetIds = unique(db.data.targetId,'rows');
        end
        % ========================================================================================

        % ========================================================================================
        % referencePointId
        % ========================================================================================    

        % Assignation of IDs to training points
        if (ismember("coordinates_m",db.data.Properties.VariableNames))
            listOfTrainingPoints   = unique(db.data.coordinates_m(db.data.dataSplitType == 1,:),'rows');
            for i = 1:1:size(listOfTrainingPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfTrainingPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfTrainingPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfTrainingPoints(i,3)));
                db.data.referencePointId(bool) = 1000 + i;
            end
            % Assignation of IDs to validation points
            listOfValidationPoints = unique(db.data.coordinates_m(db.data.dataSplitType == 2,:),'rows');
            for i = 1:1:size(listOfValidationPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfValidationPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfValidationPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfValidationPoints(i,3)));
                db.data.referencePointId(bool) = 2000 + i;
            end
            % Assignation of IDs to test points
            listOfTestPoints = unique(db.data.coordinates_m(db.data.dataSplitType == 3,:),'rows');
            for i = 1:1:size(listOfTestPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfTestPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfTestPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfTestPoints(i,3)));
                db.data.referencePointId(bool) = 3000 + i;
            end
        end
        aux = unique([db.data.referencePointId db.data.coordinates_m],'rows');
        db.metadata.referencePointIdToCoordinates = table(aux(:,1),aux(:,2:end), 'VariableNames', {'rpId','Coordinates'});

        if (ismember("coordinates_dgr",db.data.Properties.VariableNames))
            listOfTrainingPoints   = unique(db.data.coordinates_dgr(db.data.dataSplitType == 1,:),'rows');
            for i = 1:1:size(listOfTrainingPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfTrainingPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfTrainingPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfTrainingPoints(i,3)));
                db.data.referencePointId(bool) = 1000 + i;
            end
            % Assignation of IDs to validation points
            listOfValidationPoints = unique(db.data.coordinates_dgr(db.data.dataSplitType == 2,:),'rows');
            for i = 1:1:size(listOfValidationPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfValidationPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfValidationPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfValidationPoints(i,3)));
                db.data.referencePointId(bool) = 2000 + i;
            end
            % Assignation of IDs to test points
            listOfTestPoints = unique(db.data.coordinates_dgr(db.data.dataSplitType == 3,:),'rows');
            for i = 1:1:size(listOfTestPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfTestPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfTestPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfTestPoints(i,3)));
                db.data.referencePointId(bool) = 3000 + i;
            end
        end
        % ========================================================================================

        if (strcmp(db.metadata.measurementType,'RSS'))

            % Fingerprint ID
            if ~ismember("fingerprintId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows','stable');
                db.data.fingerprintId = grp;
            end
    
            % Measurement ID
            if ~ismember("measurementId",  db.data.Properties.VariableNames)
                [aux,~,grp] = unique([db.data.referencePointId db.data.orientation_angle db.data.campaignId db.data.sampleId db.data.dataSplitType db.data.anchorId(:,1) db.data.targetId(:,1) ],'rows','stable');
                db.data.measurementId = grp;
            end
     
            % ========================================================================================
            % Summary Tables
            % ========================================================================================

            % #samples, #measurements and #fingerprints per target and data  split type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),  G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nFingerprints];
            db.metadata.summaryTables.targetDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target ID', 'SplitType', '#Samples','#Measurements','#Fingerprints'} );
    
            % #samples, #measurements #fingerprints per target, anchor and data plit type
            t  = db.data.targetId(:);
            a  = db.data.anchorId(:,1);  a = a(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keyAnchor, keySplit] = findgroups(t, a, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:),     G);
            nRefPoints    = splitapply(@(x) numel(unique(x)), db.data.referencePointId(:),  G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),     G);
            auxTable = [keyTarget, keyAnchor, keySplit, nSamples, nMeasurements, nRefPoints, nFingerprints];
            db.metadata.summaryTables.targetAnchorDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target Id','Anchord Id', 'SplitType', '#Samples','#Measurements','#ReferencePoints','#Fingerprints'} );
    
    
            % Measurement Table
            measId = db.data.measurementId(:);
            [G, measurementIdList] = findgroups(measId);
            targetId   = splitapply(@(x) x(1), db.data.targetId(:),       G);
            refPtId    = splitapply(@(x) x(1), db.data.referencePointId(:),    G);
            oriAngle   = splitapply(@(x) x(1), db.data.orientation_angle(:),   G);
            fingerId   = splitapply(@(x) x(1), db.data.fingerprintId(:),       G);
            anchorId   = splitapply(@(x) x(1), db.data.anchorId(:), G);
            nSamples   = splitapply(@numel, measId, G);
            tMin       = splitapply(@min,  db.data.timestamp_ms(:), G);
            tMax       = splitapply(@max,  db.data.timestamp_ms(:), G);
            dur_s      = (tMax - tMin) / 1000;
            auxTable = [measurementIdList, targetId, anchorId, refPtId, oriAngle, fingerId, nSamples, dur_s];
            db.metadata.summaryTables.measurementTable = array2table(auxTable, 'VariableNames', {'measurementId','targetId', 'anchorId','rpId','orientation','fingerprintId','#Samples','measurement Time (s)'});
    
            % Fingerprint Table
            fpId = db.data.fingerprintId(:);
            [G, fingerprintIdList] = findgroups(fpId);
            targetId = splitapply(@(x) x(1), db.data.targetId(:),          G);
            rpId     = splitapply(@(x) x(1), db.data.referencePointId(:),  G);
            ori      = splitapply(@(x) x(1), db.data.orientation_angle(:), G);
            nMeas    = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nSamples = splitapply(@numel, fpId, G);
            tMin = splitapply(@min, db.data.timestamp_ms(:), G);
            tMax = splitapply(@max, db.data.timestamp_ms(:), G);
            measTime_s = (tMax - tMin) / 1000;
            auxTable = [fingerprintIdList, targetId, rpId, ori, nMeas, nSamples, measTime_s];
            db.metadata.summaryTables.fingerprintingTable = array2table( ...
                auxTable, ...
                'VariableNames', {'fingerprintId','targetId','rpId','orientation','#measurements','#Samples','measurement Time (s)'} );
            badTarget = splitapply(@(x) numel(unique(x))>1, db.data.targetId(:), G);
            badRp     = splitapply(@(x) numel(unique(x))>1, db.data.referencePointId(:), G);
            badOri    = splitapply(@(x) numel(unique(x))>1, db.data.orientation_angle(:), G);
            if any(badTarget | badRp | badOri)
                warning("Hay fingerprintId con campos no constantes (target/rp/orientation).");
            end
        end

        if (strcmp(db.metadata.measurementType,'MAGNETIC'))
            % Fingerprint ID
            if ~ismember("fingerprintId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows');
                db.data.fingerprintId = grp;
            end
    
            % Measurement ID
            if ~ismember("measurementId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows');
                db.data.measurementId = grp;
            end

            % Summary Tables
    
            % #samples, #measurements and #fingerprints per target and data  split type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),  G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nFingerprints];
            db.metadata.summaryTables.targetDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target ID', 'SplitType', '#Samples','#Measurements','#Fingerprints'} );
    
            % #samples, #measurements #fingerprints per target, anchor and data plit type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:),     G);
            nRefPoints    = splitapply(@(x) numel(unique(x)), db.data.referencePointId(:),  G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),     G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nRefPoints, nFingerprints];
            db.metadata.summaryTables.targetAnchorDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target Id', 'SplitType', '#Samples','#Measurements','#ReferencePoints','#Fingerprints'} );
        
            % Measurement Table
            measId = db.data.measurementId(:);
            [G, measurementIdList] = findgroups(measId);
            targetId   = splitapply(@(x) x(1), db.data.targetId(:),       G);
            refPtId    = splitapply(@(x) x(1), db.data.referencePointId(:),    G);
            oriAngle   = splitapply(@(x) x(1), db.data.orientation_angle(:),   G);
            fingerId   = splitapply(@(x) x(1), db.data.fingerprintId(:),       G);
            nSamples   = splitapply(@numel, measId, G);
            tMin       = splitapply(@min,  db.data.timestamp_ms(:), G);
            tMax       = splitapply(@max,  db.data.timestamp_ms(:), G);
            dur_s      = (tMax - tMin) / 1000;
            auxTable = [measurementIdList, targetId, refPtId, oriAngle, fingerId, nSamples, dur_s];
            db.metadata.summaryTables.measurementTable = array2table(auxTable, 'VariableNames', {'measurementId','targetId','rpId','orientation','fingerprintId','#Samples','measurement Time (s)'});
    
            % Fingerprint Table
            fpId = db.data.fingerprintId(:);
            [G, fingerprintIdList] = findgroups(fpId);
            targetId = splitapply(@(x) x(1), db.data.targetId(:),          G);
            rpId     = splitapply(@(x) x(1), db.data.referencePointId(:),  G);
            ori      = splitapply(@(x) x(1), db.data.orientation_angle(:), G);
            nMeas    = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nSamples = splitapply(@numel, fpId, G);
            tMin = splitapply(@min, db.data.timestamp_ms(:), G);
            tMax = splitapply(@max, db.data.timestamp_ms(:), G);
            measTime_s = (tMax - tMin) / 1000;
            auxTable = [fingerprintIdList, targetId, rpId, ori, nMeas, nSamples, measTime_s];
            db.metadata.summaryTables.fingerprintingTable = array2table( ...
                auxTable, ...
                'VariableNames', {'fingerprintId','targetId','rpId','orientation','#measurements','#Samples','measurement Time (s)'} );
            badTarget = splitapply(@(x) numel(unique(x))>1, db.data.targetId(:), G);
            badRp     = splitapply(@(x) numel(unique(x))>1, db.data.referencePointId(:), G);
            badOri    = splitapply(@(x) numel(unique(x))>1, db.data.orientation_angle(:), G);
            if any(badTarget | badRp | badOri)
                warning("Hay fingerprintId con campos no constantes (target/rp/orientation).");
            end
        end
        % ========================================================================================

        
        % ========================================================================================
        % Save datasetss as CSV
        mkdir('csvData')
        db.metadata.creation = datetime("today");
        writetable(db.data,strcat('csvData\',db.metadata.dbName,'.csv'),'Delimiter',' ');
        % ========================================================================================
        

    catch ERROR
        showErrorMessage(ERROR)
    end
end