function [error] = computePositioningError(estimationPos, actualPos)
% COMPUTEPOSITIONINGERROR Computes error metrics between estimated and actual positions.
%
% Syntax:
%   error = customError(estimationPos, actualPos)
%
% Description:
%   This function calculates various error metrics to evaluate the
%   accuracy of position estimates in 3D and 2D space. It computes metrics
%   such as mean error, standard deviation, percentiles, floor success rate,
%   and root mean squared error (RMSE). The outputs are organized into a
%   structure for convenient access.
%
% Inputs:
%   estimationPos - Matrix of estimated positions (Nx3), where each row
%                   represents an estimated 3D coordinate (x, y, z).
%   actualPos     - Matrix of actual positions (Nx3), where each row
%                   represents the ground truth 3D coordinate (x, y, z).
%
% Outputs:
%   error - Struct containing the following error metrics:
%       - error3D: Vector of 3D Euclidean errors for each test point.
%       - error2D: Vector of 2D Euclidean errors (ignoring z-coordinate).
%       - success: Floor success rate (percentage of correctly estimated floors).
%       - m3dErr: Mean 3D error.
%       - m3dStd: Standard deviation of 3D error.
%       - m2dErr: Mean 2D error.
%       - m2dStd: Standard deviation of 2D error.
%       - p50: 50th percentile (median) of 3D error.
%       - p80: 80th percentile of 3D error.
%       - p90: 90th percentile of 3D error.
%       - p95: 95th percentile of 3D error.
%       - p99: 99th percentile of 3D error.
%       - rmse: Root mean squared error across all dimensions (3D).
%       - summary: Summary vector containing:
%           [p50, p90, p99, m3dErr, m3dStd]
%
% Example:
%   % Define estimated and actual positions
%   estimationPos = [1 2 3; 4 5 6; 7 8 9];
%   actualPos = [1 2 3; 4.1 5 6; 6.8 7.9 8.9];
%
%   % Compute error metrics
%   errorMetrics = customError(estimationPos, actualPos);
%   
%   % Display some results
%   disp('Mean 3D Error:'); disp(errorMetrics.m3dErr);
%   disp('Floor Success Rate:'); disp(errorMetrics.success);
%
% Notes:
%   - The function handles `NaN` values by omitting them from calculations
%     where applicable (e.g., mean, standard deviation, percentiles).
%   - The input matrices `estimationPos` and `actualPos` must have the same
%     dimensions, with each row corresponding to a specific point.
%
% Author:
%   Fernando J. Aranda
%
% Date:
%   20/11/2024
%
% -------------------------------------------------------------------------

    error = struct;

    estimationPos = estimationPos(:,1:3);
    actualPos = actualPos(:,1:3);

    % Vector outouts
    error3D = sqrt(sum((estimationPos-actualPos).^2, 2));
    error.errorx = sqrt(sum((estimationPos(:,1)-actualPos(:,1)).^2, 2));
    error.errory =sqrt(sum((estimationPos(:,2)-actualPos(:,2)).^2, 2));
    error.errorz =sqrt(sum((estimationPos(:,3)-actualPos(:,3)).^2, 2));
    error2D = sqrt(sum((estimationPos(:,1:2)-actualPos(:,1:2)).^2, 2));
    
    % Single Output
    error.error3D = error3D(~isnan(error3D));
    error.error2D = error2D(~isnan(error2D));
     
    % Detection floor rate
    error.succes = sum((estimationPos(:,3) == actualPos(:,3)))/(size(estimationPos,1));
    
    % Mean 3D Error
    error.m3dErr = mean(error3D,'omitmissing');
    
    % Std 3D Error
    error.m3dStd = mean(error3D,'omitmissing');
    error.m3dStd = std(error3D,'omitmissing');

    % Mean 2D Error
    error.m2dErr = mean(error2D,'omitmissing');
    error.m2dStd = std(error2D,'omitmissing');
    
    % Median
    error.p50 = prctile(error3D,50);
    
    % Percentile 80
    error.p80 = prctile(error3D,80);
    
    % Percentile 90
    error.p90 = prctile(error3D,90);
    
    % Percentile 95
    error.p95 = prctile(error3D,95);
    
    % Percentile 99
    error.p99 = prctile(error3D,99);

    error.summary = [error.p50 error.p90 error.p99 error.m3dErr error.m3dStd];

    % RMS
    diff = estimationPos - actualPos;
    squared_diff = diff .^ 2;
    mean_squared_diff = mean(squared_diff(:));
    error.rmse = sqrt(mean_squared_diff);
    
end
