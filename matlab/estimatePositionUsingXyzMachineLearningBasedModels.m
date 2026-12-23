function [predictions] = estimatePositionUsingXyzMachineLearningBasedModels(xModel,yModel,zModel,testInput)
%ESTIMATEPOSITIONUSINGXYZMACHINELEARNINGBASEDMODELS Predict three coordinates using separate regression models.
%
%   predictions = estimatePositionUsingXyzMachineLearningBasedModels( ...
%       xModel, yModel, zModel, testInput)
%
%   Returns an nTest-by-3 matrix. Each non-function-handle model is evaluated
%   with predict for each test row. A function-handle model produces zero for
%   that axis, preserving the behavior in the original MAIN implementation.
%   Only predictions is returned; timing is handled by evaluateFinalXyzModel.
%   Errors are passed to the external showErrorMessage function.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    try
        predictions = zeros(size(testInput,1),3);
        for  i = 1:1:size(testInput,1)
            if (~isa(xModel,'function_handle'))
                predictedX = predict(xModel, testInput(i,:));
            else
                predictedX = 0;
            end
             if (~isa(yModel,'function_handle'))
                predictedY = predict(yModel, testInput(i,:));
            else
                predictedY = 0;
            end
            if (~isa(zModel,'function_handle'))
                predictedZ = predict(zModel, testInput(i,:));
            else
                predictedZ = 0;
            end
            predictions(i,:) = [predictedX predictedY predictedZ];
        end
    catch ERROR
        showErrorMessage(ERROR);
    end
end
