function idx = check_adjacent_duplicates(S)
%CHECK_ADJACENT_DUPLICATES Detect horizontal or vertical adjacent equal entries.
%
%   idx = check_adjacent_duplicates(S)
%
%   Returns 2 when any horizontally adjacent entries are equal, otherwise 1
%   when any vertically adjacent entries are equal, or 0 when neither occurs.
%   Horizontal matches take precedence. S must support elementwise equality.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    if any(any(S(:,1:end-1) == S(:,2:end), 2))
        idx = 2;
        return;
    end

    % Check vertically (columns): adjacent strings in the same column
    if any(any(S(1:end-1,:) == S(2:end,:), 1))
        idx = 1;
        return;
    end

    % No condition met
    idx = 0;
end
