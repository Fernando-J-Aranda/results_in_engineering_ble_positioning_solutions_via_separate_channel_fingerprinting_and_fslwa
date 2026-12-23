function matlabTableToLatexTable(dt)
% matlabTableToLatexTable
%   matlabTableToLatexTable(dt) takes a matlab table and converts it into a string table for latex.
%
%   Inputs:
%   dt.columnNames  -> Name of the columns
%   dt.rowNames     -> Name of the rows
%   dt.dataMatrix   -> Values to show in the table. Can include the standard deviation
%                      (see dt.stdMatrix).
%   dt.outputPath   -> Path of the output txt file.
%   dt.stdMatrix    -> Standard deviations shown next to dt.dataMatrix. If empty or absent,
%                      they are not shown.
%   dt.tableCaption -> Caption text to be added to the table.
%   dt.tableLabel   -> Table label for the latex project.
%   dt.tableType    -> 1 for table (default), 2 for table*.
%   dt.textColor    -> Optional color name for all the LaTeX text of the table (e.g. 'red').
%                      Empty (default) keeps the default color. Requires \usepackage{xcolor}.
%
%   Output:
%   Txt file with the table prepared to be copied and pasted into a latex project.
%
%
%{
    Notas:
    Esta función podría mejorarse añadiendo más información sobre emisor y
    receptor en la propia figura. Para eso habría que pasar la variable
    data directamente.

dt.columnNames, dt.rowNames,dt.dataMatrix, dt.outputPath, dt.tableCaption, dt.tableLabel, dt.valuesFormat,dt.stdMode, dt.stdMatrix,dt.tableCaption,dt.stdFormat,dt.valuesColor,dt.colorsCode
%}
% =================================================================
% NOTE: MATLAB does not process escape sequences in string literals (single- or double-quoted):
% "\begin" is exactly \begin and "\\" is exactly two backslashes (the LaTeX line break).
% Escapes are only interpreted by the format argument of fprintf/sprintf, and here every text is
% written through the argument of '%s', so it is written unchanged. Do not double the backslashes.
try

    % Latex commands
    greyRow = "\\rowcolor{lGray}";

    fontSizeValues = ["\\tiny" ...
                        "\scriptsize" ...
                        "\\footnotesize" ...
                        "\small" ...
                        "\\normalsize" ...
                        "\large" ...
                        "\Large" ...
                        "\huge" ...
                        "\Huge" ...
                        ];
    %------------------------------------------std--------------------------------
    %{
    % Nombre de las columnas
    dt.columnNames;

    % Nombre de las filas
    dt.rowNames;

    % Valores numéricos a mostrar en la tabla
    dt.dataMatrix;

    % Formato valores
    dt.valuesFormat;

    % Debe tener o no std
    dt.stdMode;

    % Formato valores std
    dt.stdFormat;

    % Si procede, valores de las desviaciones típicas
    dt.stdMatrix;

    % Tipo de tabla
    dt.tableType;

    % Color pallete
    dt.colorsCode;

    % Color for each value
    dt.valuesColor;

    % Grey scratched for od rows
    dt.greyScratched;

    % Table font size
    dt.fontSize;

    % Fichero de salida
    dt.outputPath;

    % Caption
    dt.tableCaption;

    dt.tableLabel;

    % Table format
        1 -> table*
        2 -> table
    %}

        %% Initial checks and default values
        if (~isfield(dt,"tableType"))
            dt.tableType = 1;
        end

        % If stdMatrix is empty it is assumed that no stdMatrix functions are necessary.
        if (isfield(dt,"stdMatrix"))
            if (~isempty(dt.stdMatrix))
                dt.stdMode = 1;
            end
        else
            dt.stdMode = 0;
        end

        % Default font size
        if(~isfield(dt,"fontSize"))
            dt.fontSize  = 4;
        end

        % Optional color for all the LaTeX text of the table (empty = default color)
        if (~isfield(dt,"textColor"))
            dt.textColor = "";
        end

        if(~isfield(dt,"lineseparators"))
            dt.lineseparators  = zeros(size(dt.dataMatrix,1)+1,1);
        end

        if(~isfield(dt,"greyScratched"))
            dt.greyScratched = 0;
        end

        if(~isfield(dt,"displayMatlabTable"))
            dt.displayMatlabTable = true;
        end

        % Color
        if (~isfield(dt,"valuesColor"))
            dt.valuesColor   = zeros(size(dt.dataMatrix));
        end

        if (~isfield(dt,'multiRowMode'))
            dt.multiRowMode = [0 0];
        end

        if (~isfield(dt,'multiColumnMode'))
            dt.multiColumnMode = [0 0];
        end

        if (~isfield(dt,'horizontalSeparator'))
            dt.horizontalSeparator = zeros(size(dt.dataMatrix,1),1);
        end

        if (~isfield(dt,'valuesFormat'))
            dt.valuesFormat    = strings(1, size(dt.dataMatrix,2));
            dt.valuesFormat(:) = "%.2f";
        end

        if (~isfield(dt,'stdFormat'))
            dt.stdFormat       = dt.valuesFormat;
        end

        %% Table Header
        % The output file is created
        latexFile = fopen(strcat(dt.outputPath),'w+');
        nRows     = size(dt.dataMatrix,1);
        nColumns  = size(dt.dataMatrix,2);

        % Table initialization
        if (dt.tableType == 2)
            fprintf(latexFile,'%s \n',strcat("\\begin{table*}[h!]"));
        elseif (dt.tableType == 1)
            fprintf(latexFile,'%s \n',strcat("\\begin{table}[h!]"));
        end

        % Caption size
        fprintf(latexFile,'%s \n',strcat("\captionsetup{font=",erase(fontSizeValues(dt.fontSize),'\'),"}"));

        % Caption (colored if dt.textColor is set)
        captionText = string(dt.tableCaption);
        if (strlength(dt.textColor) > 0)
            captionText = strcat("\\textcolor{",dt.textColor,"}{",captionText,"}");
        end
        fprintf(latexFile,'%s \n',strcat("\caption{",captionText,"}"));
        fprintf(latexFile,'%s \n',strcat("\centering"));

        % Font size
        fprintf(latexFile,'%s \n',strcat(fontSizeValues(dt.fontSize)));

        % Color for all the table text (requires \usepackage{xcolor} in the document)
        if (strlength(dt.textColor) > 0)
            fprintf(latexFile,'%s \n',strcat("\color{",dt.textColor,"}"));
        end

        % Table init
        if (isfield(dt,'columnSeparation'))
            fprintf(latexFile,'%s \n',strcat("\setlength{\\tabcolsep}{",num2str(dt.columnSeparation),"pt} "));
        end
        text = strcat("\\begin{tabular}{",getColumnsConfiguration(dt),"}");
        fprintf(latexFile,'%s \n',text);
        fprintf(latexFile,'%s \n',strcat("\\toprule"));

        %% Columns names
        dt.columnNamesMode = check_adjacent_duplicates(dt.columnNames);

        % Headers dt.rowNames
        for j = 1:1:size(dt.columnNames,1)
            text = "";
            for i = 1:1:size(dt.columnNames,2)
                if(i == 1)
                    if (size(dt.columnNames,1) == 2)
                        if (strcmp(dt.columnNames(1,1),dt.columnNames(2,1)))
                            if (j == 1)
                                text = strcat(text," ",strcat("\multirow{2}{*}{",dt.columnNames(1,1),"} &"));
                            else
                                text = strcat(text," & ");
                            end
                        end
                    else
                        text = strcat(text," ",writeLabel(dt.columnNames,j,i,dt.columnNamesMode));
                    end
                elseif(i == size(dt.columnNames,2))
                    if (size(dt.columnNames,1) == 2)
                        if (j == 1)
                            text = strcat(text," ",strrep(writeLabel(dt.columnNames,j,i,dt.columnNamesMode),"&"," "),"  \\ ");
                        else
                            text = strcat(text," ",strrep(writeLabel(dt.columnNames,j,i,dt.columnNamesMode),"&"," "),"  \\ \midrule");
                        end
                    else
                        text = strcat(text," ",strrep(writeLabel(dt.columnNames,j,i,dt.columnNamesMode),"&"," "),"  \\ \midrule");
                    end
                else
                    text = strcat(text," ",writeLabel(dt.columnNames,j,i,dt.columnNamesMode));
                end
            end
            fprintf(latexFile,'%s \n',text);
        end

        %% Main body of the table
        for i = 1:1:nRows
            text = "";

            % Row Names
            dt.rowNamesMode = check_adjacent_duplicates(dt.rowNames);
            for j = 1:1:size(dt.rowNames,2)
                text = strcat(text," ",writeLabel(dt.rowNames,i,j,dt.rowNamesMode));
            end

            for j = 1:1:nColumns
                if((j > 0) && (j < nColumns)) % Intermediate column
                    text = writeNewValue(text,i,j,dt);
                    text = strcat(text," & ");
                elseif(j == nColumns) % Last column of the row
                    text = writeNewValue(text,i,j,dt);
                    if (dt.horizontalSeparator(i) == 1)
                        text = strcat(text," \\ \hline");
                    else
                        text = strcat(text," \\");
                    end
                end
            end

            if(i == nRows)
                text = strcat(text," \\bottomrule ");
            else
                if (dt.lineseparators(i) == 1)
                    text = strcat(text," \midrule ");
                end
            end

            fprintf(latexFile,'%s \n',text);
        end
    catch ERROR
        showErrorMessage(ERROR);
    end

    fprintf(latexFile,'%s \n',strcat("\end{tabular}"));
    fprintf(latexFile,'%s \n',strcat("\label{table:",dt.tableLabel,"}"));

    if (dt.tableType == 2)
       fprintf(latexFile,'%s \n',strcat("\end{table*}"));
    elseif(dt.tableType == 1)
       fprintf(latexFile,'%s \n',strcat("\end{table}"));
    end

    fclose(latexFile);

    % MATLAB TABLE
    try
        if (dt.displayMatlabTable)
            auxInit = 2;
            if (size(dt.rowNames,2)==2)
                dt.rowNames = compose("%s %s", dt.rowNames(:,1), dt.rowNames(:,2));
                auxInit = 3;
            elseif (size(dt.rowNames,2)==3)
                dt.rowNames = compose("%s %s %s", dt.rowNames(:,1), dt.rowNames(:,2), dt.rowNames(:,3));
                auxInit = 4;
            end
            if (size(dt.columnNames,1)>1)
                dt.columnNames = compose("%s %s", dt.columnNames(1,:)', dt.columnNames(2,:)')';
            end
            if (size(dt.columnNames,1)>2)
                dt.columnNames = compose("%s %s", dt.columnNames(1,:)', dt.columnNames(2,:)', dt.columnNames(auxInit,:)');
            end
            matlabTable = array2table(dt.dataMatrix, 'RowNames', dt.rowNames, 'VariableNames', dt.columnNames(auxInit:end));
            disp("            ")
            disp(dt.tableCaption)
            disp(matlabTable)
            disp("            ")
        end

    catch ERROR
        showErrorMessage(ERROR);
    end


end

%% Local helpers
% ==============================================================================


function text = writeLabel(labels,i,j,type)
%WRITELABEL Return the LaTeX text that starts cell (i,j) of a label column or row.
%   type 0: plain label followed by ' &'.
%   type 1 (repeated down a column): \multirow at the first row of a run, ' & ' for the others.
%   type 2 (repeated across a row): \multicolumn at the first column of a run, '' for the others.

   if (type > 0)

       if (type == 1)     % Repeated in column
           [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(labels(:,j));
           idx = i;
       elseif (type == 2) % Repetition in row
           [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(labels(i,:));
           idx = j;
       end

       if (positionInGroup(idx) == 1 &&  groupIndex(idx)>0)
           % We are inside a group and it is the first time it appears
           if (type == 1)
                text = strcat("\multirow{",num2str(groupSize(idx)),"}{*}{",labels(i,j),"} &");
           else
                text = strcat("\multicolumn{",num2str(groupSize(idx)),"}{c}{",labels(i,j),"} ");
                if ((idx == length(labels)) || (idx+groupSize(idx)-1 == length(labels)))
                    text = strcat(text," ");
                else
                    text = strcat(text," & ");
                end
           end
       elseif (positionInGroup(idx) > 1 &&  groupIndex(idx)>0)
           if (type == 1)
                text = " & ";
           else
               text = "";
           end
       elseif (groupIndex(idx) == 0)
           text = strcat(labels(i,j)," & ");
       else
           text = strcat(labels(i,j)," & ");
       end
   else
        text = strcat(labels(i,j)," &");
   end
end


function text = getColumnsConfiguration(dt)
%{

    Latex tables indicate the shape of the columns using something like \begin{tabular}{cc|cccccc}
    this function creates this configuration using the input data structure.

    The default mode creates a centered column for each row name label, then a
    vertical separator, and then vertical column for each data column in the
    "dataMatrix" table.

    Vertical separators between the rowNames and data columns can be added using the rowNameVerticalSeparatorPosition
    and dataVerticalSeparatorPosition fields. If these fields exist they must
    contain a 1xn matrix indicating the position of the desired vertical
    separators considering the the vertical separator is just to the right of
    the value indicated by the index. Both must be considered from 1 to the
    maximum value, but their origin is different, for the row it only
    considers the row meanwhile in the case of the data matrix it starts with
    the first data column.

    The output of the function must be something like:
    Example 1 (Default): 'ccc|cccccccc' (For the case of three row name columns and 8 dataMatrix).
    Example 2 (Same as before but with rowNameVerticalSeparatorPosition = [2]  and dataVerticalSeparatorPosition = [2 4 6]) 'cc|c|cc|cc|cc|cc' (For the case of three row name columns and 8 dataMatrix).

    21/06/2025
    Fernando J. Aranda
%}

    % Default format (vertical line to separate row names from data)
    text = strcat(repmat('c', 1, size(dt.rowNames,2)),'|',repmat('c', 1, size(dt.dataMatrix,2)));

    if (isfield(dt,"rowNameVerticalSeparatorPosition"))
        for idx = 1:1:size(dt.rowNameVerticalSeparatorPosition,2)
            text = strcat(text(1:dt.rowNameVerticalSeparatorPosition(idx)),'|',text(dt.rowNameVerticalSeparatorPosition(idx+1:end)));
            dt.rowNameVerticalSeparatorPosition = dt.rowNameVerticalSeparatorPosition +1;
        end
    end

    if (isfield(dt,"dataVerticalSeparatorPosition"))
        dt.dataVerticalSeparatorPosition = dt.dataVerticalSeparatorPosition + size(dt.rowNames,2) + 1;
        for idx = 1:1:size(dt.dataVerticalSeparatorPosition,2)
            text = strcat(text(1:dt.dataVerticalSeparatorPosition(idx)),'|',text(dt.dataVerticalSeparatorPosition(idx+1:end)));
            dt.rowNameVerticalSeparatorPosition = dt.rowNameVerticalSeparatorPosition +1;
        end
    end

end


function text = writeNewValue(text,i,j,dt)
%WRITENEWVALUE Append one formatted value to the LaTeX row text.
%   Shows the value with its standard deviation in parentheses when dt.stdMode is 1,
%   wraps the value in \textcolor when dt.valuesColor(i,j) is nonzero, and writes '--' for NaN.
%   Errors are reported with showErrorMessage.

    try
        if (dt.stdMode == 1  && ~isnan(dt.stdMatrix(i,j)))
            valueText = strcat("$",num2str(dt.dataMatrix(i,j),dt.valuesFormat(j))," $ ($",num2str(dt.stdMatrix(i,j),dt.stdFormat(j)) ," $)");
        else
            valueText = strcat("$",num2str(dt.dataMatrix(i,j),dt.valuesFormat(j))," $ ");
        end

        if (dt.valuesColor(i,j) ~= 0)
            valueText = strcat(" \\textcolor{",dt.colorsCode(dt.valuesColor(i,j) ),"}{",valueText,"}");
        end

        if (isnan(dt.dataMatrix(i,j)))
            valueText = strcat("--");
        end

        text = strcat(text," ",valueText);

    catch ERROR
        showErrorMessage(ERROR)
    end
end