function [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(v)
%DETECTCONSECUTIVESTRINGGROUPS Find runs of identical consecutive strings in the cell array v.
%   positionInGroup: 1-based position inside the run (0 outside a run).
%   groupIndex: run number (0 outside a run). groupSize: run length (0 outside a run).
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
