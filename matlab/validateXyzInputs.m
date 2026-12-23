function validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest)
%VALIDATEXYZINPUTS Validate training/test matrix dimensions for XYZ regression.
%
%   validateXyzInputs(inputTraining, inputTest, outputTraining, outputTest)
%
%   Checks matching feature/reference row counts, equal feature-column counts,
%   three reference-coordinate columns, and at least two training samples.
%   This shared validator preserves the original GPR and NN checks.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    if size(inputTraining, 1) ~= size(outputTraining, 1)
        error('inputTraining and outputTraining must have the same number of rows.');
    end

    if size(inputTest, 1) ~= size(outputTest, 1)
        error('inputTest and outputTest must have the same number of rows.');
    end

    if size(inputTraining, 2) ~= size(inputTest, 2)
        error('inputTraining and inputTest must have the same number of columns.');
    end

    if size(outputTraining, 2) ~= 3 || size(outputTest, 2) ~= 3
        error('This implementation expects outputTraining and outputTest to have three columns: [x y z].');
    end

    if size(inputTraining, 1) < 2
        error('At least two training samples are required for k-fold cross-validation.');
    end
end
