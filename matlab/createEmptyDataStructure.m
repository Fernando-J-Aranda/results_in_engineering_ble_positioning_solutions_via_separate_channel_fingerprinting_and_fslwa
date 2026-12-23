function db = createEmptyDataStructure()
%CREATEEMPTYDATASTRUCTURE Initialize the observation fields used by the COLF parser.
%
%   db = createEmptyDataStructure()
%
%   Returns a structure of empty observation fields, including timestamps,
%   RSS, device and acquisition identifiers, text labels, and coordinates_m.
%   This function accepts no inputs. Legacy preallocation branches in the
%   body are unreachable for the declared interface and are preserved.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

     fields = ["timestamp_ms","rss_dBm","receiverId","transmitterId","measurementId","fingerprintId","dataSplitType","orientation_angle","referencePointId","experimentId","userId","campaignId","sampleId","dbId","bleFrequencyChannelId"];
     stringFields = ["transmitterName","receiverName","macAddress","technology"];

     db = struct;
     for idx = 1:1:size(fields,2)
         if (nargin < 2)
            db.(fields(idx)) = [];
         else
            db.(fields(idx)) = zeros(initialSize,1)*nan;
         end
     end

     for idx = 1:1:size(stringFields,2)
         if (nargin < 2)
            db.(stringFields(idx)) = [];
         else
            db.(stringFields(idx)) = strings(initialSize,1);
         end
     end

     % Fields with multiple columns
     if (nargin < 2)
        db.coordinates_m = [];
     else
        db.coordinates_m = zeros(initialSize,3)*nan;
     end

end
