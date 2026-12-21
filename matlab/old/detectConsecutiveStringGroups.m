function [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(v)
%DETECTCONSECUTIVESTRINGGROUPS Identify repeated consecutive runs in a cell vector of text.
%
%   [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(v)
%
%   Uses strcmp on cell entries. Repeated runs receive positive group IDs,
%   within-group positions, and their run lengths. Unrepeated entries retain
%   zero in all three outputs. Output arrays have the same shape as v.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    n = length(v);
    positionInGroup = zeros(size(v));
    groupIndex = zeros(size(v));
    groupSize = zeros(size(v));
    groupCounter = 0;

    i = 1;
    while i < n
        if strcmp(v{i}, v{i+1})
            % Start of a group
            groupCounter = groupCounter + 1;
            pos = 1;
            startIdx = i;
            positionInGroup(i) = pos;
            groupIndex(i) = groupCounter;
            j = i + 1;
            while j <= n && strcmp(v{j}, v{i})
                pos = pos + 1;
                positionInGroup(j) = pos;
                groupIndex(j) = groupCounter;
                j = j + 1;
            end
            groupLength = pos;
            groupSize(startIdx:j-1) = groupLength;
            i = j; % Move past the group
        else
            i = i + 1;
        end
    end
end
