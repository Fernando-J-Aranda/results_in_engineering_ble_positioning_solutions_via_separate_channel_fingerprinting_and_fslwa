function newStruct = createDataStructureTable(db)
%CREATEDATASTRUCTURETABLE Convert observation fields into a structure containing a table.
%
%   newStruct = createDataStructureTable(db)
%
%   Removes fields whose values are empty, entirely NaN, or empty strings
%   according to the original field checks. Converts the remaining structure
%   to newStruct.data and drops rows whose numeric entries are all NaN.
%   Fields must be compatible with struct2table. The result is a structure
%   containing a table, not the table itself.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    try

        % Check for empty fields
        fields = fieldnames(db);
        for i = 1:numel(fields)
            if ~strcmp(fields{i},"metadata")
                % Check if field is full of nans
                if (~isstring(db.(fields{i})))
                    if (sum(~isnan(db.(fields{i}))) == 0)
                        db.(fields{i}) = [];
                    end
                else
                    if (all(strlength(db.(fields{i})) == 0))
                        db.(fields{i}) = [];
                    end
                end

                if isempty(db.(fields{i}))
                     db = rmfield(db, fields{i});
                end
            end
        end

        % Create table
        fields = fieldnames(db);
        newStruct = struct;
        newStruct.data = struct2table(db);

        % Eliminate nan rows
        numericCols = varfun(@isnumeric, newStruct.data, 'OutputFormat', 'uniform'); % logical mask
        bool = ~all(isnan(table2array(newStruct.data(:,numericCols))),2);
        newStruct.data = newStruct.data(bool,:);

    catch  ME
        disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end

end
