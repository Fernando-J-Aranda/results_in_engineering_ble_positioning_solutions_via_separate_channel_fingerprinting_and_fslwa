function [monopolesDb, flwaDb] = parseRawDataToColfDbFormat()
% PARSERAWDATATOCOLFDBFORMAT Takes the data in the project's "rawData"
% folder, reads it and converts it into the COLF format.
%
%   parseRawDataToMatlabData() takes the rawData logs in the rawData
%   folder, which must contain the raw files as downloaded from the
%   corresponding zenodo package and transform it into an standarized
%   Canonical Observation-Level Format (COLF). The parse data is save into the
%   "matlabData" folder in the projects directory.
%
%  Inputs:
%
%  Outputs:
%   - monopolesDb: Data associated with the monopoles in the original
%   dataset and adapted to the COLF format.
%   - flwaDb: Data associated with the FLWA in the original dataset and
%   adapted to the COLF format
%
%  Notes:
%   - Check projects/Repo documentation about how to prepare the "rawData".
%   - Check the data structure format used in this project.
%   - This function make can be used only withithn the projects domain.
%   - Original
%
%  See also:

    try

        % Dependencies are provided by the project functions folder.

        % BASIC DATABASE/SOURCE INFO
        dbInfo                 = struct;
        dbInfo.dbName          = "2024_LopezPastor";

        % disp(strcat("Creating ",string(dbInfo.dbName)))

        % Log folders must be inside the "rawData" folder
        folders   = dir("rawData");

        % Index initialization for test without furniture
        testNfIdx = 1;

        % Index initialization for test with furniture
        testWfIdx = 1;

        % New empty data structure
        db = createEmptyDataStructure();

        % =============================================================================
        % MAIN LOOP over all data logs
        % =============================================================================
        %{
            Here two nested loops run over all folders, associated with
            different campaings and all files within each folder,
            associated with each point/measurement.
        %}

        % Loop over all folders
        for folderIdx = 3:1:size(folders,1)

            % Loop over all files inside each folder
            files = dir(strcat("rawData/",folders(folderIdx).name));

            for fileIdx = 3:1:size(files,1)

                % ========================================
                % Open log file and common fields
                dataTable = readtable(strcat("rawData/",folders(folderIdx).name,"/",files(fileIdx).name));
                timeStampList  = table2array(dataTable(:,1));
                receiverIdList = str2num(char(erase(string(table2array(dataTable(:,2))),'P')));
                channelList    = table2array(dataTable(:,3));
                rssList        = table2array(dataTable(:,4));
                [x, y]         = getCoordinatesFromFileName(files(fileIdx).name);


                % ========================================
                % Training Data
                if (contains(folders(folderIdx).name,"Calibration"))
                    db.dataSplitType             = [db.dataSplitType; ones(size(rssList,1),1)];
                    db.campaignId                = [db.campaignId; ones(size(rssList,1),1)];
                end

                % ========================================
                % Test data
                if (contains(folders(folderIdx).name,"Test"))

                   aux     = split(folders(folderIdx).name,'_');
                   testIdx = str2num(cell2mat(aux(3)));

                    % With forniture
                    if (contains(folders(folderIdx).name,"with_f"))
                        testIdx = testIdx*10;
                        testWfIdx = testWfIdx +1;
                    else % No forniture
                        testNfIdx = testNfIdx +1;
                    end
                    db.dataSplitType = [db.dataSplitType; 3*ones(size(rssList,1),1)];
                    db.campaignId    = [db.campaignId; testIdx*ones(size(rssList,1),1)];
                end

                % ========================================
                % Add to common structure
                db.rss_dBm                = [db.rss_dBm; rssList];
                db.timestamp_ms           = [db.timestamp_ms; timeStampList];
                db.receiverId             = [db.receiverId; receiverIdList];
                db.bleFrequencyChannelId  = [db.bleFrequencyChannelId; channelList];
                aux                       = [x.*ones(size(rssList,1),1) y.*ones(size(rssList,1),1) zeros(size(rssList,1),1)];
                db.coordinates_m          = [db.coordinates_m; aux];
                db.orientation_angle      = [db.orientation_angle; 0*ones(size(rssList,1),1)];
                db.transmitterId          = [db.transmitterId;ones(size(rssList,1),1)];
                % ========================================
            end
        end

        % ========================================================================================


        % ========================================================================================
        % Coordinates corrections
        % ========================================================================================
        %{
            The coordinates in the original plane are not correctly defined.

        For the y-axis, the indices range from -6 to +6, including yIdx = 0. This gives a total of 13 points, with a real spacing of 0.5 between consecutive points.

        For the x-axis, the indices range from -5 to +5, but 0 is not included. Therefore, the sequence jumps directly from xIdx = -1 to xIdx = 1. This breaks the direct relationship between the indices and the real distances, because this jump corresponds to 2 index units.

        To correct this, I adjust the x coordinates as follows: I subtract 0.5 from the positive values and add 0.5 to the negative values. Then, I multiply all coordinates by 0.5, which is the conversion factor from index units to real distances.

        The beacon positions were estimated using the figure from the paper as a reference. These positions are expressed as indices, so they are later converted into real coordinates.
        %}

        db.coordinates_m(boolean(db.coordinates_m(:,1) >0),1) = db.coordinates_m(boolean(db.coordinates_m(:,1) >0),1) - 0.5;
        db.coordinates_m(boolean(db.coordinates_m(:,1) <0),1) = db.coordinates_m(boolean(db.coordinates_m(:,1) <0),1) + 0.5;
        db.coordinates_m = db.coordinates_m*0.5;
        beaconCoordinates = [-3 -0.5; ...
                             -3 0.5; ...
                             3 0.5; ...
                             3 -0.5; ...
                             -4 3.5; ...
                             4 3.5; ...
                             -4 -3.5; ...
                             4 -3.5];

        beaconCoordinates(boolean(beaconCoordinates(:,1)>0),1) = beaconCoordinates(boolean(beaconCoordinates(:,1)>0),1) - 0.5;
        beaconCoordinates(boolean(beaconCoordinates(:,1)<0),1) = beaconCoordinates(boolean(beaconCoordinates(:,1)<0),1) + 0.5;
        beaconCoordinates = beaconCoordinates*0.5;
        beaconCoordinates(:,1) = beaconCoordinates(:,1) - min(db.coordinates_m(:,1));
        beaconCoordinates(:,2) = beaconCoordinates(:,2) - min(db.coordinates_m(:,2));
        db.coordinates_m(:,1) = db.coordinates_m(:,1) - min(db.coordinates_m(:,1));
        db.coordinates_m(:,2) = db.coordinates_m(:,2) - min(db.coordinates_m(:,2));
        % ========================================================================================

        % ========================================================================================
        % Complete DB creation (everything together)
        % ========================================================================================
        %{
            Database is separated into two subsets, one for the monopoles and
            another for the leaked antennas
        %}

        %===========================================================================================
        % Subset 1 - Monopoles
        originalDb = db;
        bool       = boolean(originalDb.receiverId >4);
        db         = createDataStructureTable(originalDb);
        db.data    = db.data(bool,:);

        % Create Metadata
        db.metadata                    = dbInfo;
        db.metadata.dbName             = strcat(dbInfo.dbName,"_Monopoles");
        db.metadata.receiversPositions = beaconCoordinates(5:end,:);
        db.metadata.positioningType    = "passive";
        db.metadata.measurementType    = "RSS";
        db.metadata.receiverIds        = unique(db.data.receiverId)';
        db.metadata.transmitterIds     = unique(db.data.transmitterId,'rows');
        db.metadata.receiverNames      = ["Monopoles-1","Monopoles-2","Monopoles-3","Monopoles-4"];
        db.metadata.transmitterNames   = "BLE-Transmitter";
        db.metadata.subseTag           = "Monopoles";

        % Save data
        db = standardizeColfDb(db);
        mkdir("matlabData");
        db.metadata.creation = datetime("today");
        save(strcat("matlabData\",db.metadata.dbName,".mat"),'db','-v7.3')
        monopolesDb = db;

        % ===========================================================================================
        % Subset 2 - FLWA
        db      = createDataStructureTable(originalDb);
        bool    = boolean(originalDb.receiverId<5);
        db.data = db.data(bool,:);

        % Create Metadata
        db.metadata                    = dbInfo;
        db.metadata.dbName             = strcat(dbInfo.dbName,"_LWA");
        db.metadata.receiversPositions = beaconCoordinates(1:4,:);
        db.metadata.positioningType    = "passive";
        db.metadata.receiverIds        = unique(db.data.receiverId)';
        db.metadata.transmitterIds     = unique(db.data.transmitterId,'rows');
        db.metadata.measurementType    = "RSS";
        db.metadata.receiverNames      = ["FSLWA-1","FSLWA-2","FSLWA-3","FSLWA-4"];
        db.metadata.transmitterNames   = "BLE-Transmitter";
        db.metadata.subseTag           = "FLWA";

        % Save data
        db = standardizeColfDb(db);
        db.metadata.creation = datetime("today");
        save(strcat("matlabData\",db.metadata.dbName,".mat"),'db','-v7.3');
        flwaDb = db;

        %===========================================================================================

    catch ME
         disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end
end

%% Local helpers
% ==============================================================================


function [x, y] = getCoordinatesFromFileName(filename)
%GETCOORDINATESFROMFILENAME Read the x and y position from a raw data file name split by underscores.
%   Names containing 'Test' store x and y in fields 4 and 6; other names use fields 3 and 5.
    if (contains(filename,"Test"))
        aux = split(filename,'_');
        x = str2num(string(aux(4)));
        y = str2num(string(aux(6)));
    else
        aux = split(filename,'_');
        x = str2num(string(aux(3)));
        y = str2num(string(aux(5)));
    end
end
