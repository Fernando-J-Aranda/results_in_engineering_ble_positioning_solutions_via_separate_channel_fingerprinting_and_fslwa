I% ====================================================================================================================================================
% ====================================================================================================================================================
%  BLE Positioning Solutions via Separate-Channel Fingerprinting and Frequency Scanned Antennas
% ====================================================================================================================================================
%
% Supporting code for results reproducibility.
% Submitted to: Results in Engineering (Elsevier) 10/09/2026
% Authors: Fernando J. Aranda, Antonio Hernández Mateos, José A. López Pastor, José Luis Gómez Tornero, and Fernando J. Álvarez
% Corresponding author: Fernando J. Aranda (fer@unex.es)
% Notes: Check READ_ME.pdf for documentation about the code.
% Last test: 09/09/2026
%
% Structure
% 0) Workspace preparation
% 1) Transform raw data to COLF format and create fingerprinting matrices
% 2) Positioning models training and testing with all data
%   2.1) Training the models
%   2.2) Results Table
%   2.3) CDF plots
% 3) Statistical Analysis
% 4) Database degradation and effect of obstacles
%   4.1) Estimations and error for each test set independently.
%   4.2) Performance degradation with time (no furtinute)
%   4.3) Performance degradation with changes in environement (furniture)
% 5) Measurement time effect
% 6) RSS representation (Heatmaps)
%
% EXTERNAL FUNCTIONS 
% A) Parse raw data and transformation to COLF format
% B) Fingerprinting positioning Algorithms
% B.1) GPR
% B.2) Neural Networks
% B.3) SVM
% B.4) Wk-NN
% C) Heatmaps
% D) Utils, Plots and Tables
% ====================================================================================================================================================
%
%
% ====================================================================================================================================================
% 0) Workspace preparation
% ====================================================================================================================================================
% In order to work with the database "Bluetooth Low Energy Separate Channel Fingerprinting dataset with Frequency-Scanned Antennas and Monopole",
% it must be downloaded from:
% 
% <https://zenodo.org/records/14548531 > 
% 
% The content of the .zip folder must be placed in a folder called "rawData",  at the same level that this script. This version is processed by the 
% function "parseRawDataToColfDbFormat" which transforms into a MATLAB sctructure. All other folders will be automatically generated.
% 
% [FIX] This script has been prepared to incorporate all neccesary functions within to facilitate submission. Upon acceptance, final files will be 
% added using a separete folder for all external functions

clc
clear var
close all
warning('off')  
mkdir("results")

% ====================================================================================================================================================
% 1) Transform data to COLF format and create fingerprinting matrices
% ====================================================================================================================================================
% In order to enhace data usability, here a Canonical Observation-Level Format (COLF) is used to adapt the raw data. From this format, the 
% fingerprinting datasets used are computed. The original dataset contains a calibration set and several testing sets  collected in  different days,
% with and without furniture. From each set two matrices are created, one with RSS arranged as a fingerprints and the associated coordinates matrix.
%
% - Data from the monopoles and the FSLWA are treated as different systems. 
% - For each two sets are created one taken into account channel separation (CS), where each transmitter and frequency has a particular  place in the
%  matrix, and Unified Channel (UF). where RSS from all channels are averaged.

% === From raw data to COLF ===
[monopolesDb, flwaDb] = parseRawDataToColfDbFormat();

% === From COLF to fingerprinting matrices ===
% Unified channel (UC)
fslwaUc     = colfToFingerprintingMatrices(flwaDb);
monopolesUc = colfToFingerprintingMatrices(monopolesDb);
% Channel Separation (CS)
flags.separateFrequencies = true;
fslwaSc     = colfToFingerprintingMatrices(flwaDb,flags);
monopolesSc = colfToFingerprintingMatrices(monopolesDb,flags);

% Utils for plots (used later)
pltUtils = getPlotUtils();

% ====================================================================================================================================================
% 2) Positioning models training and testing with all data
% ====================================================================================================================================================
% In this work the following fingerprinting algorithms are used: Weighted-k Nearest Neighbours (Wk-NN), Support Vector Machines (SVM), Neural Networks
% (NNet) and Gaussian Regression Process (GRP). For each algorithm a positioning model is created using cross-validation (kFold = 5) over the training 
% data to select the best hyperparameters.
% 
% For each algorithm, a model is created for (i) monopoles with UC (baseline), (ii) monopoles with CS, (iii) FSLWA with UC and (iv) FSLWA with CS.
% Once the model is trained, it is tested using all test data for each configuration available in the dataset (all days, with and without furniture).
% The functions "optimize..." are in charge of training the model and evaluating it.

try

    % ==================================================
    % 2.1) Training the models
    
    % To save the models associated with each antenna, fingerpritning type and algorithms
    models      = struct;
    % To store the error distribution
    errorStruct = struct;
    % To store average values
    resultsAvg = nan(4,4);
    resultsStd = nan(4,4);
    
    for typeId = 1:1:4
    
        switch typeId   
            case 1
                db = monopolesUc;
            case 2
                db = monopolesSc;
            case 3
                db = fslwaUc;
            case 4
                db = fslwaSc;
        end
    
        % Prepare matrices
        inputTraining  = db.target(1).dbType(1).featureMatrix;
        outputTraining = db.target(1).dbType(1).referenceMatrix(:, 1:3);
        inputTest      = db.target(1).dbType(3).featureMatrix;
        outputTest     = db.target(1).dbType(3).referenceMatrix(:, 1:3);

        % Optimization hyperparameters
        flags.measureComputationalTime = false;
        flags.completeSearch           = false;
        flags.reducedSearch            = true;
        flags.allowXYZvariability      = false;
        flags.maxTime                = 2;
        flags.trainingTime             = flags.maxTime;
        flags.kFolds                   = 5;
        flags.kfold                    = flags.kFolds;
        flags.verbose                  = 0;
        flags.acquisitionFunctionName  = 'expected-improvement-plus';
        
        % === Algorithm 1: SVM ===
        [~, ~,  modelSvm, paramsSvm,  errorSvm] = optimizeSvmFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
        models.type(typeId).algorithm(1).model  = modelSvm;
        models.type(typeId).algorithm(1).param  = paramsSvm;
        errorStruct.type(typeId).algorithm(1)   = errorSvm;
        resultsAvg(typeId,1) = errorStruct.type(typeId).algorithm(1).m3dErr;
        resultsStd(typeId,1) = errorStruct.type(typeId).algorithm(1).m3dStd;
        
        % === Algorithm 2: WkNN ===
        [~, ~, modelWkNN, paramsWkNN, errorWkNN] = optimizeWknnFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
        models.type(typeId).algorithm(2).model   = modelWkNN;
        models.type(typeId).algorithm(2).param   = paramsWkNN;
        errorStruct.type(typeId).algorithm(2)    = errorWkNN;
        resultsAvg(typeId,2) = errorStruct.type(typeId).algorithm(2).m3dErr;
        resultsStd(typeId,2) = errorStruct.type(typeId).algorithm(2).m3dStd;
        
        % === Algorithm 3: NNet ===
        [~, ~, modelNNet, paramsNNet, errorNNet] = optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags); 
        models.type(typeId).algorithm(3).model   = modelNNet;
        models.type(typeId).algorithm(3).param   = paramsNNet;
        errorStruct.type(typeId).algorithm(3)    = errorNNet;
        resultsAvg(typeId,3) = errorStruct.type(typeId).algorithm(3).m3dErr;
        resultsStd(typeId,3) = errorStruct.type(typeId).algorithm(3).m3dStd;
      
        % === Algorithm 4: GRP ===
        [~, ~,  modelGpr, paramsGpr,  errorGpr] = optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
        models.type(typeId).algorithm(4).model  = modelGpr;
        models.type(typeId).algorithm(4).param  = paramsGpr;
        errorStruct.type(typeId).algorithm(4)   = errorGpr;
        resultsAvg(typeId,4) = errorStruct.type(typeId).algorithm(4).m3dErr;
        resultsStd(typeId,4) = errorStruct.type(typeId).algorithm(4).m3dStd;

    end 
catch ME
    disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

% ==============================
% 2.2) Results Table

% === Table: Comparative results All algorithms and all antenna/type cpmbinations ====
dt.rowNames            = ["SVM";"Wk-NN";"NNet";"GPR"];
dt.columnNames         = ["Algorithm", "Monopoles UC", "Monopoles SC", "FSLWA UC", "FSLWA SC"];
dt.valuesFormat        = ["%.2f","%.2f","%.2f","%.2f","%.2f"];
dt.dataMatrix          = resultsAvg';  
dt.stdMatrix           = resultsStd';  
dt.outputPath          = strcat("results\comparativeTable.tex");                        
dt.tableCaption        = strcat("Performance for each % hardware considering both UCF and SCF and the four tested algorithms.");  
dt.tableLabel          = strcat("comparativeTable");
dt.fontSize = 2;
matlabTableToLatexTable(dt);

% ==============================
% 2.3) CDF plots

% === Figures:  CDFs for all antenna/fingerpritning combinations ===
for algorithmIdx = 1:1:4

    switch algorithmIdx
        case 1
            algorithmName = "SVM";
        case 2
            algorithmName = "WkNN";
        case 3 
            algorithmName = "NNet";
        case 4
            algorithmName = "GRP";
    end

    % === Figure  ===
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30]); 
    h(1) = cdfplot(errorStruct.type(1).algorithm(algorithmIdx).error3D);
    h(1).Color = pltUtils.advancePalette(1,:);
    h(1).LineWidth = 4;
    hold on
    h(2) = cdfplot(errorStruct.type(2).algorithm(algorithmIdx).error3D);
    h(2).Color = pltUtils.advancePalette(2,:);
    h(2).LineWidth = 4;
    hold on
    h(3) = cdfplot(errorStruct.type(3).algorithm(algorithmIdx).error3D);
    h(3).Color = pltUtils.advancePalette(3,:);
    h(3).LineWidth = 4;
    hold on
    h(4) = cdfplot(errorStruct.type(4).algorithm(algorithmIdx).error3D);
    h(4).Color = pltUtils.advancePalette(4,:);
    h(4).LineWidth = 4;
    hold on
    set(gca, 'FontSize', pltUtils.ticsSize) 
    title(algorithmName,'FontSize',pltUtils.titleSize,'FontName', 'Times New Roman','Interpreter','none')
    ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('Monopole UC','Monopole SP','FSLWA UC','FSLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/cdf_",algorithmName,'.pdf'),'-dpdf');
    % savefig(fig,strcat("results/cdf_",algorithmName,'.fig'))
    % === end figure ===
end

% === Figures: CDFs for each algorithm ===
for typeIdx = 1:1:4

    switch typeIdx
        case 1
            typeName = "Monopoles UC";
        case 2
            typeName = "Monopoles SC";
        case 3 
            typeName = "FSLWA UC";
        case 4
            typeName = "FSLWA SC";
    end

    % ===   Figure ===
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30]); 
    h(1) = cdfplot(errorStruct.type(typeIdx).algorithm(1).error3D);
    h(1).Color = pltUtils.advancePalette(1,:);
    h(1).LineWidth = 4;
    hold on
    h(2) = cdfplot(errorStruct.type(typeIdx).algorithm(2).error3D);
    h(2).Color = pltUtils.advancePalette(2,:);
    h(2).LineWidth = 4;
    hold on
    h(3) = cdfplot(errorStruct.type(typeIdx).algorithm(3).error3D);
    h(3).Color = pltUtils.advancePalette(3,:);
    h(3).LineWidth = 4;
    hold on
    h(4) = cdfplot(errorStruct.type(typeIdx).algorithm(4).error3D);
    h(4).Color = pltUtils.advancePalette(4,:);
    h(4).LineWidth = 4;
    hold on
    set(gca, 'FontSize', pltUtils.ticsSize) 
    title(typeName,'FontSize',pltUtils.titleSize,'FontName', 'Times New Roman','Interpreter','none')
    ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('SVM','W$k$-NN','GPR','MLP','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize,'Interpreter','latex');
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/cdf_",typeName,'.pdf'),'-dpdf');
    % savefig(fig,strcat("results/cdf_",typeName,'.pdf'));
    % ===  end figure ===
end

% ====================================================================================================================================================
% 3) Statistical Analysis
% ====================================================================================================================================================
% This section evaluates whether the differences among the four antenna-channel configurations are statistically significant. A 2×22 \times 22×2 
% factorial linear mixed-effects model is fitted to the logarithm of the positioning error, using antenna type and fingerprinting strategy as the
% main factors. The two antenna types are Monopole and FSLWA, and the two fingerprinting strategies are Unified Channel (UC) and Separate Channel (SC).
% 
% The model also includes the interaction between antenna type and fingerprinting strategy, which allows us to determine whether the effect of channel
% separation depends on the antenna used.The positioning algorithm is included as an additional factor to control for algorithm-dependent differences,
% but comparing algorithms is not the objective of this analysis. Position is included as a random effect to account for repeated measurements at the 
% same physical location. After fitting the model, marginal ANOVA tests are used to evaluate the significance of the fixed effects at the 5% 
% significance level. Finally, planned pairwise comparisons are performed to verify whether the proposed configuration, FSLWA + SC, significantly 
% outperforms the other alternatives.

% Create table with all data
M = [];

try
    for typeId = 1:1:4
        for algorithmIdx = 1:1:4
    
            % Monopoles vs FSLWA
            if (typeId==1 || typeId == 2)
                antenna = 1;
            else
                antenna = 2;
            end
    
            % UC vs SC
            if (typeId==1 || typeId == 3)
                channel = 1;
            else
                channel = 2;
            end
            
            nSamples = size(errorStruct.type(typeId).algorithm(algorithmIdx).error3D,1);
            sampleID = (1:nSamples).';
            M = [M; ...
                sampleID, ...
                outputTest, ...
                ones(nSamples,1)*algorithmIdx, ...
                ones(nSamples,1)*antenna, ...
                ones(nSamples,1)*channel, ...
                errorStruct.type(typeId).algorithm(algorithmIdx).error3D];
    
        end
    end
catch ME
    disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

% Transform into table
algorithmLabels = ["WkNN", "GPR", "MLP", "SVM"];
antennaLabels   = ["Monopole", "FSLWA"];
channelLabels   = ["UC", "CS"];

% Extract columns
sampleID = M(:,1);
x = M(:,2);
y = M(:,3);
z = M(:,4);
algorithmID = M(:,5);
antennaID   = M(:,6);
channelID   = M(:,7);
error = M(:,8);
    
% Create position ID from 3D coordinates
coord = round([x y z], 6);
[~, ~, positionID] = unique(coord, 'rows', 'stable');

% Create table
T = table();
T.positionID = categorical(positionID);
T.x = x;
T.y = y;
T.z = z;
T.sampleID = categorical(sampleID);
T.positionID = categorical(positionID);
T.algorithm = categorical(algorithmLabels(algorithmID).');
T.antenna = categorical(antennaLabels(antennaID).');
T.channelMode = categorical(channelLabels(channelID).');
T.error = double(error);

% Optional combined configuration column
T.configuration = categorical(string(T.antenna) + "_" + string(T.channelMode));

% Remove missing or invalid errors
T = T(isfinite(T.error), :);

% Log-error response
delta = 0.01;
T.logError = log(T.error + delta);

model = fitlme(T, ...
    'logError ~ antenna*channelMode + algorithm + (1|positionID)', ...
    'FitMethod', 'REML', ...
    'DummyVarCoding', 'effects');
anova(model, 'DFMethod', 'satterthwaite');

anovaTable = anova(model, 'DFMethod', 'satterthwaite');
disp(anovaTable)
meanTable = groupsummary(T,{'antenna','channelMode'},{'mean','std','median'}, 'error');
disp(meanTable)

% Second part
T.configuration = categorical( ...
string(T.antenna) + "_" + string(T.channelMode));

competitors = ["Monopole_UC", "Monopole_CS", "FSLWA_UC"];
referenceConfig = "FSLWA_CS";
keyVars = {'sampleID','positionID','algorithm'};
reference = T(T.configuration == referenceConfig, [keyVars, {'error'}]);
reference.Properties.VariableNames{'error'} = 'errorReference';
resultsContrast = table();

for i = 1:numel(competitors)

    competitor = T(T.configuration == competitors(i), [keyVars, {'error'}]);
    competitor.Properties.VariableNames{'error'} = 'errorCompetitor';

    % Important: this should now be one-to-one
    P = innerjoin(competitor, reference, 'Keys', keyVars);

    % Diagnostic check
    if height(P) ~= height(reference)
        warning("Unexpected number of paired rows for %s.", competitors(i));
    end

    P.logRatio = log((P.errorCompetitor + delta) ./ (P.errorReference + delta));
    contrastModel = fitlme(P,'logRatio ~ algorithm + (1|positionID)', 'FitMethod','REML','DummyVarCoding', 'effects');
    [~, ~, stats] = fixedEffects(contrastModel,'DFMethod', 'satterthwaite');

    interceptRow = strcmp(stats.Name, '(Intercept)');

    logRatio = stats.Estimate(interceptRow);
    pValue = stats.pValue(interceptRow);

    errorRatio = exp(logRatio);
    improvementPercent = 100 * (1 - 1/errorRatio);

    resultsContrast = [resultsContrast; table( ...
        competitors(i), ...
        logRatio, ...
        errorRatio, ...
        improvementPercent, ...
        pValue, ...
        'VariableNames', { ...
        'competitor', ...
        'logRatio', ...
        'errorRatioCompetitorOverFSLWA_CS', ...
        'improvementPercent', ...
        'rawP'})];
end

resultsContrast.holmP = holmAdjust(resultsContrast.rawP);
resultsContrast.significant = ...
    resultsContrast.holmP < 0.05 & ...
    resultsContrast.errorRatioCompetitorOverFSLWA_CS > 1;
disp(resultsContrast)

% ====================================================================================================================================================
% 4) Database degradation and effect of obstacles
% ====================================================================================================================================================
% 
% In the previous block, the models were tested using data from all test days. In this section, we compute the results for each day independently. 
% Data from each day are identified using the |campaignId| variable, whose value corresponds  to the number of days elapsed since the training data
% were collected. These results are used in the following block to generate the outputs for the temporal degradation analysis, both with and without
% obstacles.
%
% ===============================================================
% 4.1) Estimations and error for each test set independently.

try
    resultsMonopolesUc      = [];
    resultsMonopolesUcStd   = [];
    resultsMonopolesSc      = [];
    resultsMonopolesScStd   = [];
    resultsFlwaUc           = [];
    resultsFlwaUcStd        = [];
    resultsFlwaSc           = [];
    resultsFlwaScStd        = [];
    flags.camapaignsIds = [1 8 15 22 29 51 86 94 150 220 290 510 940];
    
    for campaignId = flags.camapaignsIds
        for typeId = 1:1:4
    
            switch typeId   
                case 1
                    db = monopolesUc;
                case 2
                    db = monopolesSc;
                case 3
                    db = fslwaUc;
                case 4
                    db = fslwaSc;
            end
        
            % Prepare matrices
            inputTraining  = db.target(1).dbType(1).featureMatrix;
            inputTest      = db.target(1).dbType(3).featureMatrix;
            outputTraining = db.target(1).dbType(1).referenceMatrix;
            outputTest     = db.target(1).dbType(3).referenceMatrix;
        
            % Filter only Campaigns without furniture (1 2 3 5 7 9 11 12)
            bool       = ismember(outputTest(:,4),campaignId);
            inputTest  = inputTest(bool,:);
            outputTest = outputTest(bool,:);
        
            % Only coordinates
            outputTraining = outputTraining(:, 1:3);
            outputTest     = outputTest(:, 1:3);
        
            % Comparison
            flags.measureComputationalTime = false;
            flags.completeSearch           = false;
            flags.allowXYZvariability      = false;
            flags.maxTime                  = 5;
            
            % Estimations  and errors
            estimations = models.type(typeId).algorithm(1).model(inputTest);
            errorSvm    = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).algorithm(2).model(inputTest);
            errorWkNN   = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).algorithm(3).model(inputTest);
            errorNNet   = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).algorithm(4).model(inputTest);
            errorGpr    = computePositioningError(estimations, outputTest); 
    
            switch typeId   
                case 1
                    resultsMonopolesUc    = [resultsMonopolesUc;    errorSvm.m3dErr errorWkNN.m3dErr errorNNet.m3dErr errorGpr.m3dErr];
                    resultsMonopolesUcStd = [resultsMonopolesUcStd; errorSvm.m3dStd  errorWkNN.m3dStd  errorNNet.m3dStd  errorGpr.m3dStd];
                case 2
                    resultsMonopolesSc    = [resultsMonopolesSc;    errorSvm.m3dErr errorWkNN.m3dErr errorNNet.m3dErr errorGpr.m3dErr];
                    resultsMonopolesScStd = [resultsMonopolesScStd; errorSvm.m3dStd  errorWkNN.m3dStd  errorNNet.m3dStd  errorGpr.m3dStd];
                case 3
                    resultsFlwaUc    = [resultsFlwaUc;    errorSvm.m3dErr errorWkNN.m3dErr errorNNet.m3dErr errorGpr.m3dErr];
                    resultsFlwaUcStd = [resultsFlwaUcStd; errorSvm.m3dStd  errorWkNN.m3dStd  errorNNet.m3dStd  errorGpr.m3dStd];
                case 4
                    resultsFlwaSc    = [resultsFlwaSc;    errorSvm.m3dErr errorWkNN.m3dErr errorNNet.m3dErr errorGpr.m3dErr];
                    resultsFlwaScStd = [resultsFlwaScStd; errorSvm.m3dStd  errorWkNN.m3dStd errorNNet.m3dStd  errorGpr.m3dStd];
            end
        end
    end
catch ME
         disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

% ===================================================================
% 4.2) Performance degradation with time (no furtinute)

% === Database degradation, no obstacles ===
idx  = [1:1:7];  
days = [1 8 15 22 29 51 86]; 

pltUtils = getPlotUtils();

% Final figure size close to IEEE one-column width
figWidth  = 9.0;   % cm
figHeight = 6.5;   % cm

% Font sizes for final printed figure
tickSize   = 10;
labelSize  = 12;
legendSize = 9;

% Plot style
markerSize = 6;
lineWidth  = 1.4;

for algorithmIdx = 1:4

    switch algorithmIdx
        case 1
            algorithmName = "SVM";
        case 2
            algorithmName = "WkNN";
        case 3
            algorithmName = "NNet";
        case 4
            algorithmName = "GPR";
    end

    % Select days actually used in the plot
    daysSelected = days(:);

    % If 'days' contains all days and 'idx' selects the subset, use this instead:
    % daysSelected = days(idx);

    % === Figure: Days without furniture ===
    fig = figure( ...
        'Units','centimeters', ...
        'Position',[2 2 figWidth figHeight], ...
        'PaperUnits','centimeters', ...
        'PaperSize',[figWidth figHeight], ...
        'PaperPosition',[0 0 figWidth figHeight], ...
        'Color','w');

    ax = axes(fig);

    plot(ax, daysSelected, resultsMonopolesUc(idx,algorithmIdx), '-*', ...
        'Color', pltUtils.advancePalette(1,:), ...
        'MarkerSize', markerSize, ...
        'LineWidth', lineWidth);
    hold(ax, 'on');

    plot(ax, daysSelected, resultsMonopolesSc(idx,algorithmIdx), '-*', ...
        'Color', pltUtils.advancePalette(2,:), ...
        'MarkerSize', markerSize, ...
        'LineWidth', lineWidth);

    plot(ax, daysSelected, resultsFlwaUc(idx,algorithmIdx), '-*', ...
        'Color', pltUtils.advancePalette(3,:), ...
        'MarkerSize', markerSize, ...
        'LineWidth', lineWidth);

    plot(ax, daysSelected, resultsFlwaSc(idx,algorithmIdx), '-*', ...
        'Color', pltUtils.advancePalette(4,:), ...
        'MarkerSize', markerSize, ...
        'LineWidth', lineWidth);

    hold(ax, 'off');

    grid(ax, 'on');
    box(ax, 'on');

    set(ax, ...
        'FontSize', tickSize, ...
        'FontName', 'Times New Roman', ...
        'LineWidth', 0.8);

    xlabel(ax, 'Days', ...
        'FontSize', labelSize, ...
        'FontName', 'Times New Roman', ...
        'Interpreter','none');

    ylabel(ax, 'Error (m)', ...
        'FontSize', labelSize, ...
        'FontName', 'Times New Roman', ...
        'Interpreter','none');

    Lgnd = legend(ax, ...
        'Monopole UC', ...
        'Monopole SC', ...
        'FSLWA UC', ...
        'FSLWA SC', ...
        'Location','northoutside', ...
        'FontName','Times New Roman', ...
        'FontSize',legendSize, ...
        'Interpreter','none');

    % Use 2 columns for one-column IEEE figures.
    % If you prefer a single horizontal legend, use 4.
    Lgnd.NumColumns = 2;

    % Make the plot occupy most of the figure
    ax.Position = [0.15 0.17 0.80 0.62];

    outputFolder = 'results';
    if ~exist(outputFolder, 'dir')
        mkdir(outputFolder);
    end

    outputFile = fullfile(outputFolder, ...
        sprintf('timeEvolution_%s.pdf', algorithmName));

    exportgraphics(fig, outputFile, ...
        'ContentType','vector', ...
        'BackgroundColor','white');

    close(fig);
    % === end figure ===

    % === Summary table === 
    MonopolesUcRelativeIncrease = ...
        100 * (resultsMonopolesUc(idx(end),algorithmIdx) - ...
               resultsMonopolesUc(idx(1),algorithmIdx)) / ...
               resultsMonopolesUc(idx(1),algorithmIdx);

    MonopolesScRelativeIncrease = ...
        100 * (resultsMonopolesSc(idx(end),algorithmIdx) - ...
               resultsMonopolesSc(idx(1),algorithmIdx)) / ...
               resultsMonopolesSc(idx(1),algorithmIdx);

    FlwaUcRelativeIncrease = ...
        100 * (resultsFlwaUc(idx(end),algorithmIdx) - ...
               resultsFlwaUc(idx(1),algorithmIdx)) / ...
               resultsFlwaUc(idx(1),algorithmIdx);

    FlwaScRelativeIncrease = ...
        100 * (resultsFlwaSc(idx(end),algorithmIdx) - ...
               resultsFlwaSc(idx(1),algorithmIdx)) / ...
               resultsFlwaSc(idx(1),algorithmIdx);

    MonopolesUc_p = polyfit(daysSelected, ...
        resultsMonopolesUc(idx,algorithmIdx), 1);

    MonopolesSc_p = polyfit(daysSelected, ...
        resultsMonopolesSc(idx,algorithmIdx), 1);

    FlwaUc_p = polyfit(daysSelected, ...
        resultsFlwaUc(idx,algorithmIdx), 1);

    FlwaSc_p = polyfit(daysSelected, ...
        resultsFlwaSc(idx,algorithmIdx), 1);

    data = [ ...
        resultsMonopolesUc(idx(1),algorithmIdx), ...
        resultsMonopolesUc(idx(end),algorithmIdx), ...
        MonopolesUcRelativeIncrease, ...
        MonopolesUc_p(1); ...

        resultsMonopolesSc(idx(1),algorithmIdx), ...
        resultsMonopolesSc(idx(end),algorithmIdx), ...
        MonopolesScRelativeIncrease, ...
        MonopolesSc_p(1); ...

        resultsFlwaUc(idx(1),algorithmIdx), ...
        resultsFlwaUc(idx(end),algorithmIdx), ...
        FlwaUcRelativeIncrease, ...
        FlwaUc_p(1); ...

        resultsFlwaSc(idx(1),algorithmIdx), ...
        resultsFlwaSc(idx(end),algorithmIdx), ...
        FlwaScRelativeIncrease, ...
        FlwaSc_p(1)];

    dt.rowNames = [ ...
        "Monopoles UC"; ...
        "Monopoles SC"; ...
        "FSLWA UC"; ...
        "FSLWA SC"];

    dt.columnNames = [ ...
        "Configuration", ...
        "Error day 1", ...
        "Error day 94", ...
        "Increase", ...
        "Slope (m/day)"];

    dt.valuesFormat = ["%.2f","%.2f","%.2f","%.2f"];
    dt.dataMatrix   = data;

    dt.outputPath = fullfile("results", ...
        sprintf("timeEvolution_%s.tex", algorithmName));

    dt.tableCaption = "";
    dt.tableLabel   = "timeEvolution";
    dt.fontSize     = 2;

    matlabTableToLatexTable(dt);
    % === end table ===

end

% ======================================================================
% 4.3) Performance degradation with changes in environement (furniture)

idxFur    = [9 10 11 12];
idxNoFur  = [3 4 5 7 ]; 
days      = [15 22 29 52];

% === Figure ===
fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30]); 
plot(days,resultsMonopolesUc(idxNoFur,2),'-*','Color',pltUtils.advancePalette(1,:));
hold on
plot(days,resultsMonopolesSc(idxFur,2)','-*','Color',pltUtils.advancePalette(2,:));
set(gca, 'FontSize', pltUtils.ticsSize) 
xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
Lgnd = legend('No obstacles','Obstacles','FSLWA UC','FSLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
Lgnd.NumColumns = 4;
print(fig,strcat("results/Analysis_obstacles",'.pdf'),'-dpdf');



% ====================================================================================================================================================
% 5) Measurement time effect
% ====================================================================================================================================================
% In this section we reduce the number of samples considered to create the test fingerprint to analyze if FSLWA can mantein the same level of accuracy
% using less measurements.

% === Measurement time ===
 try

    resultsAvg           = nan(4,8);
    resultsStd           = nan(4,8);
    resultsRaw           = nan(4,8);
    errorStruct          = struct;
    nMeasurementTimeList = 1:1:8;

    for measurementTimeIdx = 1:1:8

        flags =  struct();
        flags.nSamplesForTesting = nMeasurementTimeList(measurementTimeIdx);
    
        % Unified channel (UC)
        fslwaUc      = colfToFingerprintingMatrices(flwaDb,flags);
        monopolesUc = colfToFingerprintingMatrices(monopolesDb,flags);
        
        % Channel Separation (CS)
        flags.separateFrequencies = true;
        fslwaSc      = colfToFingerprintingMatrices(flwaDb,flags);
        monopolesSc = colfToFingerprintingMatrices(monopolesDb,flags);
    
        for typeId = 1:1:4
        
            switch typeId   
                case 1
                    db = monopolesUc;
                case 2
                    db = monopolesSc;
                case 3
                    db = fslwaUc;
                case 4
                    db = fslwaSc;
            end
        
            % Prepare matrices (models are already trained, so only test data)
            inputTest  = db.target(1).dbType(3).featureMatrix;
            outputTest = db.target(1).dbType(3).referenceMatrix;
        
            % Filter only canpaigns without furniture
            camapaignsIds = [1 8 15 22 29 51 86 94];
            bool          = ismember(outputTest(:,4),camapaignsIds);
            inputTest     = inputTest(bool,:);
            outputTest    = outputTest(bool,:);
    
            % Only coordinates
            outputTest  = outputTest(:, 1:3);
 
            % Estimations and error (using only WkNN)
            estimations = models.type(typeId).algorithm(2).model(inputTest);
            error = computePositioningError(estimations, outputTest);
            resultsAvg(typeId,measurementTimeIdx) = error.m3dErr;
            resultsStd(typeId,measurementTimeIdx) = error.m3dStd;
               
        end 
    end
catch ME
     disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end
    
% === Figure  ===
pltUtils = getPlotUtils();

% Final figure size close to IEEE one-column width
figWidth  = 9.0;   % cm
figHeight = 6.5;   % cm

% Font sizes for final printed figure
tickSize   = 8;
labelSize  = 10;
legendSize = 8;

fig = figure( ...
    'Units','centimeters', ...
    'Position',[2 2 figWidth figHeight], ...
    'PaperUnits','centimeters', ...
    'PaperSize',[figWidth figHeight], ...
    'PaperPosition',[0 0 figWidth figHeight], ...
    'Color','w');

ax = axes(fig);

xVals = 1:8;

plot(ax, xVals, resultsAvg(1,:), '-*', ...
    'Color', pltUtils.advancePalette(1,:), ...
    'MarkerSize', 6, ...
    'LineWidth', 1.4);
hold(ax, 'on');

plot(ax, xVals, resultsAvg(2,:), '-*', ...
    'Color', pltUtils.advancePalette(2,:), ...
    'MarkerSize', 6, ...
    'LineWidth', 1.4);

plot(ax, xVals, resultsAvg(3,:), '-*', ...
    'Color', pltUtils.advancePalette(3,:), ...
    'MarkerSize', 6, ...
    'LineWidth', 1.4);

plot(ax, xVals, resultsAvg(4,:), '-*', ...
    'Color', pltUtils.advancePalette(4,:), ...
    'MarkerSize', 6, ...
    'LineWidth', 1.4);

hold(ax, 'off');

grid(ax, 'on');
box(ax, 'on');

set(ax, ...
    'FontSize', tickSize, ...
    'FontName', 'Times New Roman', ...
    'LineWidth', 0.8);

xlabel(ax, '# Measurements', ...
    'FontSize', labelSize, ...
    'FontName', 'Times New Roman', ...
    'Interpreter','none');

ylabel(ax, 'Error (m)', ...
    'FontSize', labelSize, ...
    'FontName', 'Times New Roman', ...
    'Interpreter','none');

Lgnd = legend(ax, ...
    'Monopoles UC', ...
    'Monopoles SC', ...
    'FSLWA UC', ...
    'FSLWA SC', ...
    'Location','northoutside', ...
    'FontName','Times New Roman', ...
    'FontSize',legendSize, ...
    'Interpreter','none');

Lgnd.NumColumns = 2;

% Make the axes occupy most of the figure
ax.Position = [0.15 0.17 0.80 0.62];

% Export
outputFolder = 'results';
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

veraloutputFile = fullfile(outputFolder, 'measurementTime.pdf');
exportgraphics(fig, outputFile,'ContentType','vector', 'BackgroundColor','white');
 savefig(fig,fullfile(outputFolder, 'measurementTime.fig'));
 % === end figure ===

% ==================================================================================================================================================== 
% 6) RSS representation (Heatmaps)
% ====================================================================================================================================================

 for typeId = 2:2:4

    switch typeId   
        case 2
            db = monopolesSc;
            plotName = "monopolesSc";
             label = "Monopole";
        case 4
            db = fslwaSc;
            plotName = "fslwaSc";
            label = "FSLWA";
    end

    % Prepare matrices
    inputTraining  = db.target(1).dbType(1).featureMatrix;
    outputTraining = db.target(1).dbType(1).referenceMatrix;

    % Plot heatmap (external function)
    heatmaps = plotRSSHeatmapsGrid(plotName,inputTraining, outputTraining(:,1:2), 0.5,'natural',label);
 end

% ====================================================================================================================================================
% ====================================================================================================================================================
% EXTERNAL FUNCTIONS 
% ====================================================================================================================================================
%
%
% ====================================================================================================================================================
% A) Parse raw data and transformation to COLF format
% ====================================================================================================================================================
function matrixDB = colfToFingerprintingMatrices(db, flags)
% COLFTOFINGERPRINTINGMATRICES Convert a COLF database into matrix notation.
%
%   matrixDB = colfToFingerprintingMatrices(db) converts a database
%
%

  try
        % -------- Defaults ---------------------------------------------------------
        if nargin < 2, flags = struct; end
        if ~isfield(flags,'separateFrequencies'),          flags.separateFrequencies  = false; end
        
        % -------- Target x split combinations available ---------------------
        %{
            TODO: Check, it is better to compute it individually for each
            case.
     
        %}
        combVars                 = {'targetId','dataSplitType'};
        existingVars             = combVars(ismember(combVars, db.data.Properties.VariableNames));
        targetSplitGrid          = unique(db.data(:,existingVars), 'rows');
        nTargetSplitCombinations = size(targetSplitGrid,1);
        
        % ---- Spatial reference combinations ---------------------------------------
        combVars = {'orientation_angle','referencePointId','campaignId'};
        existingVars  = combVars(ismember(combVars, db.data.Properties.VariableNames));
        referenceGrid = unique(db.data(:,existingVars), 'rows');
        nReference    = height(referenceGrid);

        % ---- Create anchor list (source of information) ---------------
        %{
            Here the set of "anchors/Receivers" is different if we
            considered channel sepration or unified channel.
        %}
        if (flags.separateFrequencies)
            combVars                = {'anchorId','bleFrequencyChannelId'};
            existingVars            = combVars(ismember(combVars, db.data.Properties.VariableNames));
            anchorCombinations      = unique(db.data(:,existingVars), 'rows');
            nAnchors                = height(anchorCombinations);
        else
            combVars                = {'anchorId'};
            existingVars            = combVars(ismember(combVars, db.data.Properties.VariableNames));
            anchorCombinations      = unique(db.data(:,existingVars), 'rows');
            nAnchors                = height(anchorCombinations);
        end

        matrixDB = struct;
        summaryTable = [];

        % =====================================================================================
        % NESTED LOOPS
        % ====================================================================================
        %{
            All fingerprinting matrices are created in this nested loops.
            - Loop 1: Target and split combination: for each iteration a
            set of feature and reference matrices is created.
            - Loop 2: Spatial references. This loops runs over all
            different time/space references considered.
            - Loop 3: Anchors/receivers.
            
            Each nested loops has a filtered data: dataF1, dataF2, dataF3
            with data selected for the particular case. Since they are
            nested dataF3 is include in dataF2 which is included in dataF1.
    
        %}

        % ======================================================
        % LOOP 1 - Target split (from db.data -> dataF1)
        for targetSplitIdx = 1:1:nTargetSplitCombinations

            % Filter current target and split type
            targetId  = targetSplitGrid.targetId(targetSplitIdx);
            splitType = targetSplitGrid.dataSplitType(targetSplitIdx);
            bool      = boolean((db.data.targetId == targetId) & (db.data.dataSplitType == splitType));
            dataF1    = db.data(bool, :);

            if ~isempty(dataF1)

                % Prealloc
                
                combVars = {'orientation_angle','referencePointId','campaignId'};
                existingVars    = combVars(ismember(combVars, dataF1.Properties.VariableNames));
                referenceGrid   = unique(dataF1(:,existingVars), 'rows');
                nReference      = height(referenceGrid);
                featureMatrix   = NaN(nReference, nAnchors);
                referenceMatrix = NaN(nReference, 4);

                % ======================================================
                % Loop 2: Spatial references (from db.data -> dataF2)
                for referenceIdx = 1:1:nReference
                    
                    bool = boolean((dataF1.orientation_angle == referenceGrid.orientation_angle(referenceIdx)) & ...
                                   (dataF1.referencePointId == referenceGrid.referencePointId(referenceIdx)) & ...
                                   (dataF1.campaignId == referenceGrid.campaignId(referenceIdx)));
                    dataF2 = dataF1(bool,:);

                    % Coordinates [x y z ]
                    coords     = unique(dataF2.coordinates_m, 'rows', 'stable');
                    campaignId = unique(dataF2.campaignId);
                    if isempty(coords), coords = [NaN NaN NaN campaignId]; end
                    referenceMatrix(referenceIdx,:)       = [coords(1,1:3) campaignId];

                    % ======================================================
                    % Loop 3 - Anchors
                    for anchorIdx = 1:1:nAnchors
                    
                        if (flags.separateFrequencies)
                            bool = boolean((dataF2.anchorId == anchorCombinations.anchorId(anchorIdx)) & ...
                                   (dataF2.bleFrequencyChannelId == anchorCombinations.bleFrequencyChannelId(anchorIdx)));
                        else
                            bool = boolean(dataF2.anchorId == anchorCombinations.anchorId(anchorIdx));
                        end
                        dataF3 = dataF2(bool,:);

                        % Only used in the measurement time evolution
                        % analysis
                        if (isfield(flags,"nSamplesForTesting"))
                            [~, idx] = sort(dataF3.timestamp_ms, 'ascend');    % T.MyVar is the variable to sort by
                            dataF3 = dataF3(idx, :);    
                            dataF3 = dataF3(1:1:flags.nSamplesForTesting,:);
                        end
                    
                        if (~isempty(dataF3.rss_dBm))
                            featureMatrix(referenceIdx,anchorIdx) = mean(dataF3.rss_dBm);
                        else
                            featureMatrix(referenceIdx,anchorIdx) = nan;
                        end

                    end % Anchords
                end % Fingerprints

                % Missing or default values handle
                if (any(isnan(featureMatrix), 'all'))
                    for missingValueProcessingTechniqueIdx = 1:1:nMissingValuesTechniques                    
                        featureMatrix(:,:) = min(db.data.rss_dBm);
                    end
                end

                % ---------- Store --------------------------------------------------------------
                matrixDB.target(targetId).targetIdx = targetId;
                matrixDB.target(targetId).dbType(splitType).featureMatrix   = featureMatrix;
                matrixDB.target(targetId).dbType(splitType).referenceMatrix = referenceMatrix;
                summaryTable = [summaryTable; targetId splitType height(dataF1) nAnchors nReference];

            else

                % No data case
                matrixDB.target(targetId).targetIdx = targetId;
                matrixDB.target(targetId).dbType(splitType).featureMatrix   = [];
                matrixDB.target(targetId).dbType(splitType).referenceMatrix = [NaN NaN NaN];
                summaryTable = [summaryTable; targetId splitType 0 nAnchors 0];
            end
       end

        % ======================================================
        % END NESTED LOOPS
        % ======================================================

        matrixDB.summaryTable = summaryTable;
     
    catch ME
        disp(getRepot(ME, 'extended', 'hyperlinks', 'on'));
    end
end

% === Auxiliar functions ===
function v = getFirstOrNaN(T, name, targetSplitIdx)
    if ismember(name, T.Properties.VariableNames)
        v = T.(name)(targetSplitIdx);
    else
        v = NaN;
    end
end

function out = safeGet(mdb, tIdx, splitIdx, fieldName, cols)
    out = [];
    if isfield(mdb,'target') && numel(mdb.target)>=tIdx ...
            && numel(mdb.target(tIdx).dbType)>=splitIdx ...
            && isfield(mdb.target(tIdx).dbType(splitIdx), fieldName)
        M = mdb.target(tIdx).dbType(splitIdx).(fieldName);
        if ~isempty(M)
            if ndims(M)==3
                out = M(:,:,1);  % first feature by default
            else
                out = M(:,cols);
            end
        end
    end
end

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

        %% TODO: Delete path
        addpath("C:\Users\34664\Main\Matlab");

        % BASIC DATABASE/SOURCE INFO
        dbInfo                 = struct;
        dbInfo.dbName          = "2024_LopezPastor";

        disp(strcat("Creating ",string(dbInfo.dbName)))
     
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

function db = standardizeColfDb(db)
% STANDARDIZECOLFDB Complete and standardize a COLF database structure.
%
%   db = standardizeColfDb(db) takes a MATLAB structure following the
%   Canonical Observation-Level Format (COLF) and completes its internal
%   representation. The function identifies missing fields, assigns default
%   values when required, prepares transmitter/receiver identifiers, and
%   generates the hierarchical identifiers used to organize observations,
%   measurement windows, and fingerprints/acquisitions.
%
%   The input structure is expected to contain, at least, a table named
%   db.data. Each row in db.data represents one observation, i.e., one
%   individual recorded datum together with its associated labels, contextual
%   information, and metadata.
%
%   Input
%   -----
%   db : struct
%       MATLAB structure following the COLF representation, but not
%       necessarily fully completed or standardized.
%
%   Output
%   ------
%   db : struct
%       Same MATLAB structure after completing missing fields, preparing
%       transmitter/receiver information, and assigning standardized
%       identifiers.
%
%   Main operations
%   ---------------
%   1) Complete missing or empty fields.
%
%      If required COLF fields are not present in db.data, they are created
%      automatically when possible. For example, if measurementId and
%      fingerprintId are not provided, they are inferred from the available
%      information. In this default assignment, observations associated with
%      the same relevant acquisition conditions are grouped into the same
%      measurement window or fingerprint/acquisition, depending on the
%      available receiver, transmitter, position, orientation, and timing
%      information.
%
%   2) Prepare transmitter and receiver identifiers.
%
%      The function identifies the role of transmitters and receivers
%      depending on whether the system is active or passive. It also prepares
%      internal maps to account for transmitters or receivers with multiple
%      slots, channels, antennas, or equivalent sub-identifiers.
%
%   3) Assign hierarchical identifiers.
%
%      The function assigns or completes the following identifiers:
%
%         observationId   - Identifier of each individual observation.
%         measurementId   - Identifier of each measurement window.
%         fingerprintId   - Identifier of each fingerprint/acquisition.
%         campaignId      - Identifier of the acquisition campaign.
%         experimentId    - Identifier of the experiment or dataset subset.
%
%      If campaignId or experimentId are not provided, a default value of 1
%      is assigned to all rows.
%
%   Common fields in db.data
%   ------------------------
%      observationId
%      measurementId
%      fingerprintId
%      campaignId
%      experimentId
%      sampleId
%      timestamp_ms
%      receiverId
%      transmitterId
%      targetId
%      anchorId
%      dataSplitType
%      receiverNames
%      transmitterNames
%      coordinates_m
%      orientation_deg
%      longitude_deg
%      latitude_deg
%
%   Notes
%   -----
%   The COLF follows an observation-level, record-oriented structure. Each
%   row represents a single observation. Several observations can belong to
%   the same measurement window, and several measurement windows can belong
%   to the same fingerprint/acquisition.
%

    try

        % ========================================================================================
        % Missing Fieds
        % ========================================================================================
        %{
            A

        %}

        % The sensors table may or may not include some fields.
        if ~ismember('orientation_angle', db.data.Properties.VariableNames)
           db.data.orientation_angle = zeros(size(db.data,1),1);
        end

        if ~ismember('campaignId', db.data.Properties.VariableNames)
           db.data.campaignId = zeros(size(db.data,1),1);
        end

        if ~ismember('sampleId', db.data.Properties.VariableNames)
           db.data.sampleId = zeros(size(db.data,1),1);
        end

        if ~ismember('timestamp_ms', db.data.Properties.VariableNames)
           db.data.timestamp_ms = zeros(size(db.data,1),1);
        end

        if ~ismember('receiverId', db.data.Properties.VariableNames)
           db.data.receiverId = ones(size(db.data,1),1);
        end

        if ~ismember('dataSplitType', db.data.Properties.VariableNames)
           db.data.dataSplitType = ones(size(db.data,1),1);
        end

        if (strcmp(db.metadata.measurementType,'RSS'))
            if (~isfield(db.metadata,"transmitterNames"))
                db.metadata.transmitterNames = compose("Transmitter-%d", 1:1:size(unique(db.data.transmitterId,'rows'),1));
            end
        end

        if (~isfield(db.metadata,"receiverNames"))
            db.metadata.receiverNames = compose("Receiver-%d", 1:1:size(unique(db.data.receiverId,'rows'),1));
        end

        if (~isfield(db.metadata,"coordinates_m") && isfield(db.metadata,"longitude_dgr") && isfield(db.metadata,"latitude_dgr"))
            db.data.coordinates_dgr = [db.data.longitude_dgr db.data.latitude_dgr];
            db.metadata.coordinates_units = "dgr";
        else
            db.metadata.coordinates_units = "m";
        end

        if ~ismember('referencePointId', db.data.Properties.VariableNames)
           db.data.referencePointId = zeros(size(db.data,1),1)*nan;
        end

        % Database labes
        aux = split(db.metadata.dbName,"_");
        db.metadata.datasourceTag = strcat(aux(1)," ",aux(2));
        db.metadata.labelForTable = strcat(db.metadata.datasourceTag," ",db.metadata.subseTag);

        % Sort rows
        db.data = sortrows(db.data, {'referencePointId','dataSplitType','timestamp_ms'}, {'ascend','ascend','ascend'});
        % ========================================================================================
        


        % ========================================================================================
        % Transmitters and receivers - Targets and Anchors
        % ========================================================================================
        if (strcmp(db.metadata.measurementType,'RSS'))

            % Transmitters and receivers with slots
            %{
                In case of having datasets with multiple transmissions slots I think it is better to ahve two lists. 
                One with 2 IDs and another with just one. The correspondence between them is kept in the metadata  I
            %}
            if (size(db.data.transmitterId,2) == 2)
               [uniqueTransmitterIds b] =  unique(db.data.transmitterId,'rows');
               newTransmitterId = zeros(size(db.data.transmitterId,1),1);
               idMapForSlots = zeros(size(uniqueTransmitterIds,1),3);
               for idx = 1:1:size(uniqueTransmitterIds,1)
                    bool = boolean((db.data.transmitterId(:,1) == uniqueTransmitterIds(idx,1)).*(db.data.transmitterId(:,2) == uniqueTransmitterIds(idx,2)));
                    newTransmitterId(bool) = idx;
                    idMapForSlots(idx,:) = [idx uniqueTransmitterIds(idx,1) uniqueTransmitterIds(idx,2)];
               end 
               db.data.transmitterId = newTransmitterId;
               db.metadata.uniqueTransmitterIdToTransmitterAndSlotId = array2table(idMapForSlots, 'VariableNames', {'uniqueId','transmitterId','slotId'});
               db.metadata.hasTransmitterSlots = true;
            else
                db.metadata.hasTransmitterSlots = true;
            end

            db.metadata.receiverIds    = unique(db.data.receiverId,'rows');
            db.metadata.transmitterIds = unique(db.data.transmitterId,'rows');
            if (strcmp(db.metadata.positioningType,"active"))
                db.data.targetId        = db.data.receiverId;
                db.data.anchorId        = db.data.transmitterId;  
                db.metadata.targetNames = db.metadata.receiverNames; 
                db.metadata.anchorNames = db.metadata.transmitterNames; 
            else
                db.data.anchorId         = db.data.receiverId;
                db.data.targetId         = db.data.transmitterId;
                db.metadata.targetNames  = db.metadata.transmitterNames; 
                db.metadata.anchordNames = db.metadata.receiverNames; 
            end
            db.metadata.anchorIds = unique(db.data.anchorId,'rows');
            db.metadata.targetIds = unique(db.data.targetId,'rows');
        else
            db.metadata.receiverIds    = unique(db.data.receiverId,'rows');
            db.data.Properties.VariableNames{'receiverId'}    = 'targetId';
            db.metadata.targetIds = unique(db.data.targetId,'rows');
        end
        % ========================================================================================

        % ========================================================================================
        % referencePointId
        % ========================================================================================    

        % Assignation of IDs to training points
        if (ismember("coordinates_m",db.data.Properties.VariableNames))
            listOfTrainingPoints   = unique(db.data.coordinates_m(db.data.dataSplitType == 1,:),'rows');
            for i = 1:1:size(listOfTrainingPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfTrainingPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfTrainingPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfTrainingPoints(i,3)));
                db.data.referencePointId(bool) = 1000 + i;
            end
            % Assignation of IDs to validation points
            listOfValidationPoints = unique(db.data.coordinates_m(db.data.dataSplitType == 2,:),'rows');
            for i = 1:1:size(listOfValidationPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfValidationPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfValidationPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfValidationPoints(i,3)));
                db.data.referencePointId(bool) = 2000 + i;
            end
            % Assignation of IDs to test points
            listOfTestPoints = unique(db.data.coordinates_m(db.data.dataSplitType == 3,:),'rows');
            for i = 1:1:size(listOfTestPoints,1)
                bool = boolean((db.data.coordinates_m(:,1) == listOfTestPoints(i,1)) .* ...
                               (db.data.coordinates_m(:,2) == listOfTestPoints(i,2)) .* ...
                               (db.data.coordinates_m(:,3) == listOfTestPoints(i,3)));
                db.data.referencePointId(bool) = 3000 + i;
            end
        end
        aux = unique([db.data.referencePointId db.data.coordinates_m],'rows');
        db.metadata.referencePointIdToCoordinates = table(aux(:,1),aux(:,2:end), 'VariableNames', {'rpId','Coordinates'});

        if (ismember("coordinates_dgr",db.data.Properties.VariableNames))
            listOfTrainingPoints   = unique(db.data.coordinates_dgr(db.data.dataSplitType == 1,:),'rows');
            for i = 1:1:size(listOfTrainingPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfTrainingPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfTrainingPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfTrainingPoints(i,3)));
                db.data.referencePointId(bool) = 1000 + i;
            end
            % Assignation of IDs to validation points
            listOfValidationPoints = unique(db.data.coordinates_dgr(db.data.dataSplitType == 2,:),'rows');
            for i = 1:1:size(listOfValidationPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfValidationPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfValidationPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfValidationPoints(i,3)));
                db.data.referencePointId(bool) = 2000 + i;
            end
            % Assignation of IDs to test points
            listOfTestPoints = unique(db.data.coordinates_dgr(db.data.dataSplitType == 3,:),'rows');
            for i = 1:1:size(listOfTestPoints,1)
                bool = boolean((db.data.coordinates_dgr(:,1) == listOfTestPoints(i,1)) .* ...
                               (db.data.coordinates_dgr(:,2) == listOfTestPoints(i,2)) .* ...
                               (db.data.coordinates_dgr(:,3) == listOfTestPoints(i,3)));
                db.data.referencePointId(bool) = 3000 + i;
            end
        end
        % ========================================================================================

        if (strcmp(db.metadata.measurementType,'RSS'))

            % Fingerprint ID
            if ~ismember("fingerprintId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows','stable');
                db.data.fingerprintId = grp;
            end
    
            % Measurement ID
            if ~ismember("measurementId",  db.data.Properties.VariableNames)
                [aux,~,grp] = unique([db.data.referencePointId db.data.orientation_angle db.data.campaignId db.data.sampleId db.data.dataSplitType db.data.anchorId(:,1) db.data.targetId(:,1) ],'rows','stable');
                db.data.measurementId = grp;
            end
     
            % ========================================================================================
            % Summary Tables
            % ========================================================================================

            % #samples, #measurements and #fingerprints per target and data  split type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),  G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nFingerprints];
            db.metadata.summaryTables.targetDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target ID', 'SplitType', '#Samples','#Measurements','#Fingerprints'} );
    
            % #samples, #measurements #fingerprints per target, anchor and data plit type
            t  = db.data.targetId(:);
            a  = db.data.anchorId(:,1);  a = a(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keyAnchor, keySplit] = findgroups(t, a, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:),     G);
            nRefPoints    = splitapply(@(x) numel(unique(x)), db.data.referencePointId(:),  G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),     G);
            auxTable = [keyTarget, keyAnchor, keySplit, nSamples, nMeasurements, nRefPoints, nFingerprints];
            db.metadata.summaryTables.targetAnchorDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target Id','Anchord Id', 'SplitType', '#Samples','#Measurements','#ReferencePoints','#Fingerprints'} );
    
    
            % Measurement Table
            measId = db.data.measurementId(:);
            [G, measurementIdList] = findgroups(measId);
            targetId   = splitapply(@(x) x(1), db.data.targetId(:),       G);
            refPtId    = splitapply(@(x) x(1), db.data.referencePointId(:),    G);
            oriAngle   = splitapply(@(x) x(1), db.data.orientation_angle(:),   G);
            fingerId   = splitapply(@(x) x(1), db.data.fingerprintId(:),       G);
            anchorId   = splitapply(@(x) x(1), db.data.anchorId(:), G);
            nSamples   = splitapply(@numel, measId, G);
            tMin       = splitapply(@min,  db.data.timestamp_ms(:), G);
            tMax       = splitapply(@max,  db.data.timestamp_ms(:), G);
            dur_s      = (tMax - tMin) / 1000;
            auxTable = [measurementIdList, targetId, anchorId, refPtId, oriAngle, fingerId, nSamples, dur_s];
            db.metadata.summaryTables.measurementTable = array2table(auxTable, 'VariableNames', {'measurementId','targetId', 'anchorId','rpId','orientation','fingerprintId','#Samples','measurement Time (s)'});
    
            % Fingerprint Table
            fpId = db.data.fingerprintId(:);
            [G, fingerprintIdList] = findgroups(fpId);
            targetId = splitapply(@(x) x(1), db.data.targetId(:),          G);
            rpId     = splitapply(@(x) x(1), db.data.referencePointId(:),  G);
            ori      = splitapply(@(x) x(1), db.data.orientation_angle(:), G);
            nMeas    = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nSamples = splitapply(@numel, fpId, G);
            tMin = splitapply(@min, db.data.timestamp_ms(:), G);
            tMax = splitapply(@max, db.data.timestamp_ms(:), G);
            measTime_s = (tMax - tMin) / 1000;
            auxTable = [fingerprintIdList, targetId, rpId, ori, nMeas, nSamples, measTime_s];
            db.metadata.summaryTables.fingerprintingTable = array2table( ...
                auxTable, ...
                'VariableNames', {'fingerprintId','targetId','rpId','orientation','#measurements','#Samples','measurement Time (s)'} );
            badTarget = splitapply(@(x) numel(unique(x))>1, db.data.targetId(:), G);
            badRp     = splitapply(@(x) numel(unique(x))>1, db.data.referencePointId(:), G);
            badOri    = splitapply(@(x) numel(unique(x))>1, db.data.orientation_angle(:), G);
            if any(badTarget | badRp | badOri)
                warning("Hay fingerprintId con campos no constantes (target/rp/orientation).");
            end
        end

        if (strcmp(db.metadata.measurementType,'MAGNETIC'))
            % Fingerprint ID
            if ~ismember("fingerprintId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows');
                db.data.fingerprintId = grp;
            end
    
            % Measurement ID
            if ~ismember("measurementId",  db.data.Properties.VariableNames)
                [~,~,grp] = unique([db.data.targetId(:,1) db.data.orientation_angle db.data.referencePointId db.data.campaignId db.data.sampleId db.data.dataSplitType],'rows');
                db.data.measurementId = grp;
            end

            % Summary Tables
    
            % #samples, #measurements and #fingerprints per target and data  split type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),  G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nFingerprints];
            db.metadata.summaryTables.targetDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target ID', 'SplitType', '#Samples','#Measurements','#Fingerprints'} );
    
            % #samples, #measurements #fingerprints per target, anchor and data plit type
            t  = db.data.targetId(:);
            st = db.data.dataSplitType(:);
            [G, keyTarget, keySplit] = findgroups(t, st);
            nSamples      = splitapply(@numel, t, G);
            nMeasurements = splitapply(@(x) numel(unique(x)), db.data.measurementId(:),     G);
            nRefPoints    = splitapply(@(x) numel(unique(x)), db.data.referencePointId(:),  G);
            nFingerprints = splitapply(@(x) numel(unique(x)), db.data.fingerprintId(:),     G);
            auxTable = [keyTarget, keySplit, nSamples, nMeasurements, nRefPoints, nFingerprints];
            db.metadata.summaryTables.targetAnchorDataSplitTable = array2table( ...
                auxTable, ...
                'VariableNames', {'Target Id', 'SplitType', '#Samples','#Measurements','#ReferencePoints','#Fingerprints'} );
        
            % Measurement Table
            measId = db.data.measurementId(:);
            [G, measurementIdList] = findgroups(measId);
            targetId   = splitapply(@(x) x(1), db.data.targetId(:),       G);
            refPtId    = splitapply(@(x) x(1), db.data.referencePointId(:),    G);
            oriAngle   = splitapply(@(x) x(1), db.data.orientation_angle(:),   G);
            fingerId   = splitapply(@(x) x(1), db.data.fingerprintId(:),       G);
            nSamples   = splitapply(@numel, measId, G);
            tMin       = splitapply(@min,  db.data.timestamp_ms(:), G);
            tMax       = splitapply(@max,  db.data.timestamp_ms(:), G);
            dur_s      = (tMax - tMin) / 1000;
            auxTable = [measurementIdList, targetId, refPtId, oriAngle, fingerId, nSamples, dur_s];
            db.metadata.summaryTables.measurementTable = array2table(auxTable, 'VariableNames', {'measurementId','targetId','rpId','orientation','fingerprintId','#Samples','measurement Time (s)'});
    
            % Fingerprint Table
            fpId = db.data.fingerprintId(:);
            [G, fingerprintIdList] = findgroups(fpId);
            targetId = splitapply(@(x) x(1), db.data.targetId(:),          G);
            rpId     = splitapply(@(x) x(1), db.data.referencePointId(:),  G);
            ori      = splitapply(@(x) x(1), db.data.orientation_angle(:), G);
            nMeas    = splitapply(@(x) numel(unique(x)), db.data.measurementId(:), G);
            nSamples = splitapply(@numel, fpId, G);
            tMin = splitapply(@min, db.data.timestamp_ms(:), G);
            tMax = splitapply(@max, db.data.timestamp_ms(:), G);
            measTime_s = (tMax - tMin) / 1000;
            auxTable = [fingerprintIdList, targetId, rpId, ori, nMeas, nSamples, measTime_s];
            db.metadata.summaryTables.fingerprintingTable = array2table( ...
                auxTable, ...
                'VariableNames', {'fingerprintId','targetId','rpId','orientation','#measurements','#Samples','measurement Time (s)'} );
            badTarget = splitapply(@(x) numel(unique(x))>1, db.data.targetId(:), G);
            badRp     = splitapply(@(x) numel(unique(x))>1, db.data.referencePointId(:), G);
            badOri    = splitapply(@(x) numel(unique(x))>1, db.data.orientation_angle(:), G);
            if any(badTarget | badRp | badOri)
                warning("Hay fingerprintId con campos no constantes (target/rp/orientation).");
            end
        end
        % ========================================================================================

        
        % ========================================================================================
        % Save datasetss as CSV
        mkdir('csvData')
        db.metadata.creation = datetime("today");
        writetable(db.data,strcat('csvData\',db.metadata.dbName,'.csv'),'Delimiter',' ');
        % ========================================================================================
        

    catch ERROR
        showErrorMessage(ERROR)
    end
end

% ==================================================================================================================================
% Secondary functions
% ==================================================================================================================================
function [x, y] = getCoordinatesFromFileName(filename)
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

function newStruct = createDataStructureTable(db)
% CREATEDATASTRUCTURETABLE Convert a structure of column vectors into a table.
%
%   newTable = createDataStructureTable(db) takes a MATLAB structure whose
%   fields contain column-wise data and converts the non-empty fields into a
%   table. The field names of the input structure are used as the variable
%   names of the output table.
%
%   Empty fields are removed before creating the table. Therefore, only
%   fields containing valid information are included in the final table.
%
%   Input
%   -----
%   db : struct
%       MATLAB structure in which each field contains the data associated
%       with one variable or column.
%
%   Output
%   ------
%   newTable : table
%       Table created from the non-empty fields of db. Each remaining field
%       of db becomes one column of the table.
%
%   Notes
%   -----
%   This function is useful for building COLF-compatible data tables from
%   intermediate structures where each field has been generated separately.
%   All non-empty fields should have compatible lengths so that they can be
%   concatenated into the same table.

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

function db = createEmptyDataStructure()
% CRETEEMPTYDATASTRUCTRE Creates a new empty data structre for a dataset.
%
% db = createEmptyDataStructure() Creates a new empty data structure with
% the neccesary fields for the dataset.
% 
% Input:
%
% Output: 
%   - db: Matlab-based structure with the initialization of the data fields.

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

% ====================================================================================================================================================
% B) Fingerprintin Positioning Algorithms
% ====================================================================================================================================================

function [predictions] = estimatePositionUsingXyzMachineLearningBasedModels(xModel,yModel,zModel,testInput)
% ESTIMATEPOSITIONUSINGXYZMACHINELEARNINGBASEDMODELS - Predicts 3D positions using separate regression models for each coordinate.
%
% Syntax:
%   [predictions, posTimes] = estimatePositionUsingXyzMachineLearningBasedModels(xModel, yModel, zModel, testInput)
%
% Description:
%   This function estimates 3D positions by applying individual regression
%   models to each coordinate (X, Y, Z) based on provided test feature vectors.
%   Due to MATLAB's regression models handling only single-output variables,
%   separate models are trained for each coordinate. The function then combines
%   the predictions from these models to form the final 3D position estimates.
%
% Inputs:
%   xModel  - Trained regression model for the X-coordinate.
%   yModel  - Trained regression model for the Y-coordinate.
%   zModel  - Trained regression model for the Z-coordinate.
%   testInput - Matrix of test features.
%
% Outputs:
%   predictions - Matrix of predicted positions, with each row representing
%                 the [X, Y, Z] coordinates for a corresponding test observation.
%
% See also: See machine learning-fingerprinting based models.
%
%   Fernando J. Aranda
%   25/08/2024
% -------------------------------------------------------------------------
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

% ====================================================================================================================================================
% B.1) Gaussian Process Regression

function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, resultsStructure] = optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZEGAUSSIANPROCESSFINGERPRINTINGPOSITIONING
% Tune Gaussian Process Regression fingerprinting-positioning models using
% k-fold cross-validation over the training data only. The independent test
% set is used only after selecting the hyperparameters.

    try

        % =======================================
        % Initialization and default options
        % =======================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        nTrainingSamples = size(inputTraining, 1);
        validateXyzInputs_gpr(inputTraining, inputTest, outputTraining, outputTest);

        opt = normalizeGprOptions(optimizationOptions, nTrainingSamples);
        hyperparameters = getGaussianProcessHyperparameters();

        % =======================================
        % Hyperparameter grid
        % =======================================
        if opt.completeSearch
            basisFunctionList  = hyperparameters.basisFunction.completeRange;
            kernelFunctionList = hyperparameters.kernelFunction.completeRange;
            standardizeList    = hyperparameters.standardize.completeRange;
            fitMethodList      = hyperparameters.fitMethod.completeRange;
            predictMethodList  = hyperparameters.predictMethod.completeRange;
        else
            basisFunctionList  = hyperparameters.basisFunction.reducedRange;
            kernelFunctionList = hyperparameters.kernelFunction.reducedRange;
            standardizeList    = hyperparameters.standardize.reducedRange;
            fitMethodList      = hyperparameters.fitMethod.reducedRange;
            predictMethodList  = hyperparameters.predictMethod.reducedRange;
        end

        basisFunctionList  = string(basisFunctionList(:));
        kernelFunctionList = string(kernelFunctionList(:));
        standardizeList    = logical(standardizeList(:));
        fitMethodList      = string(fitMethodList(:));
        predictMethodList  = string(predictMethodList(:));

        if isempty(basisFunctionList) || isempty(kernelFunctionList) || isempty(standardizeList) || ...
                isempty(fitMethodList) || isempty(predictMethodList)
            error('At least one GPR hyperparameter list is empty.');
        end

        % =======================================
        % One-coordinate configurations
        % =======================================
        nBasis   = numel(basisFunctionList);
        nKernel  = numel(kernelFunctionList);
        nStd     = numel(standardizeList);
        nFit     = numel(fitMethodList);
        nPredict = numel(predictMethodList);

        [basisIdx, kernelIdx, stdIdx, fitIdx, predictIdx] = ndgrid( ...
            1:nBasis, 1:nKernel, 1:nStd, 1:nFit, 1:nPredict);

        coordBasisVec   = basisFunctionList(basisIdx(:));
        coordKernelVec  = kernelFunctionList(kernelIdx(:));
        coordStdVec     = standardizeList(stdIdx(:));
        coordFitVec     = fitMethodList(fitIdx(:));
        coordPredictVec = predictMethodList(predictIdx(:));

        nCoordComb = numel(coordBasisVec);

        % =======================================
        % XYZ configuration expansion
        % =======================================
        if opt.allowXYZvariability

            nCombRequested = nCoordComb^3;

            if nCombRequested > opt.maxCombinations
                error(['The requested GPR grid has %.0f combinations. Reduce the search space, ', ...
                       'set allowXYZvariability=false, or increase optimizationOptions.maxCombinations.'], ...
                       nCombRequested);
            end

            [xConfigIdx, yConfigIdx, zConfigIdx] = ndgrid( ...
                1:nCoordComb, 1:nCoordComb, 1:nCoordComb);

            xConfigIdx = xConfigIdx(:);
            yConfigIdx = yConfigIdx(:);
            zConfigIdx = zConfigIdx(:);

        else

            xConfigIdx = (1:nCoordComb).';
            yConfigIdx = xConfigIdx;
            zConfigIdx = xConfigIdx;
        end

        basisVecX = coordBasisVec(xConfigIdx);
        basisVecY = coordBasisVec(yConfigIdx);
        basisVecZ = coordBasisVec(zConfigIdx);

        kernelVecX = coordKernelVec(xConfigIdx);
        kernelVecY = coordKernelVec(yConfigIdx);
        kernelVecZ = coordKernelVec(zConfigIdx);

        standardizeVecX = coordStdVec(xConfigIdx);
        standardizeVecY = coordStdVec(yConfigIdx);
        standardizeVecZ = coordStdVec(zConfigIdx);

        fitMethodVecX = coordFitVec(xConfigIdx);
        fitMethodVecY = coordFitVec(yConfigIdx);
        fitMethodVecZ = coordFitVec(zConfigIdx);

        predictMethodVecX = coordPredictVec(xConfigIdx);
        predictMethodVecY = coordPredictVec(yConfigIdx);
        predictMethodVecZ = coordPredictVec(zConfigIdx);

        nComb = numel(basisVecX);

        allResultFields = hyperparameters.allResultsTableFields;
        if isstring(allResultFields)
            allResultFields = cellstr(allResultFields);
        end

        nHyperparameterColumns = 15;
        nTimingColumns         = 2;
        nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns - nTimingColumns;

        if nSummaryColumns <= 0
            error('Invalid GPR results table schema.');
        end

        resultFields = allResultFields(nHyperparameterColumns + 1:end);

        % =======================================
        % K-fold generation over training data
        % =======================================
        foldId = createKFoldGroups_gpr(nTrainingSamples, opt.kFolds, opt.rngSeed);

        % =======================================
        % MAIN LOOP with parallel computing
        % =======================================
        ITConst   = parallel.pool.Constant(inputTraining);
        OTConst   = parallel.pool.Constant(outputTraining);
        foldConst = parallel.pool.Constant(foldId);
        optConst  = parallel.pool.Constant(opt);

        rowsMetrics = cell(nComb, 1);
        rowsStatus  = cell(nComb, 1);

        parfor idx = 1:nComb

            inputTraining_i  = ITConst.Value;
            outputTraining_i = OTConst.Value;
            foldId_i         = foldConst.Value;
            opt_i            = optConst.Value;

            basisX = basisVecX(idx);
            basisY = basisVecY(idx);
            basisZ = basisVecZ(idx);

            kernelX = kernelVecX(idx);
            kernelY = kernelVecY(idx);
            kernelZ = kernelVecZ(idx);

            standardizeX = standardizeVecX(idx);
            standardizeY = standardizeVecY(idx);
            standardizeZ = standardizeVecZ(idx);

            fitMethodX = fitMethodVecX(idx);
            fitMethodY = fitMethodVecY(idx);
            fitMethodZ = fitMethodVecZ(idx);

            predictMethodX = predictMethodVecX(idx);
            predictMethodY = predictMethodVecY(idx);
            predictMethodZ = predictMethodVecZ(idx);

            try

                foldSummaries = nan(opt_i.kFolds, nSummaryColumns);

                % =======================================
                % Cross-validation over training data
                % =======================================
                for foldIdx = 1:opt_i.kFolds

                    validationMask = (foldId_i == foldIdx);
                    trainingMask   = ~validationMask;

                    inputFoldTraining  = inputTraining_i(trainingMask, :);
                    outputFoldTraining = outputTraining_i(trainingMask, :);

                    inputValidation    = inputTraining_i(validationMask, :);
                    outputValidation   = outputTraining_i(validationMask, :);

                    seedOffset = 1000000 + idx * 1000 + foldIdx * 10;

                    [xModel, yModel, zModel] = trainXyzFitrgpModels( ...
                        inputFoldTraining, outputFoldTraining, ...
                        basisX, basisY, basisZ, ...
                        kernelX, kernelY, kernelZ, ...
                        standardizeX, standardizeY, standardizeZ, ...
                        fitMethodX, fitMethodY, fitMethodZ, ...
                        predictMethodX, predictMethodY, predictMethodZ, ...
                        opt_i, false, seedOffset);

                    estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
                        xModel, yModel, zModel, inputValidation);

                    errStats = computePositioningError(estimations, outputValidation);
                    currentSummary = errStats.summary(:).';

                    if numel(currentSummary) ~= nSummaryColumns
                        error('computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                            numel(currentSummary), nSummaryColumns);
                    end

                    foldSummaries(foldIdx, :) = currentSummary;
                end

                cvSummary = mean(foldSummaries, 1, 'omitnan');

                % Timing is intentionally not measured during CV.
                rowsMetrics{idx} = [cvSummary, nan, nan];
                rowsStatus{idx}  = "ok";

            catch comboError

                rowsMetrics{idx} = nan(1, nSummaryColumns + nTimingColumns);
                rowsStatus{idx}  = string(comboError.message);
            end
        end

        % =======================================
        % Results table from cross-validation
        % =======================================
        cvMetricsMat = cell2mat(rowsMetrics);

        hyperparameterTable = table( ...
            basisVecX, kernelVecX, standardizeVecX, fitMethodVecX, predictMethodVecX, ...
            basisVecY, kernelVecY, standardizeVecY, fitMethodVecY, predictMethodVecY, ...
            basisVecZ, kernelVecZ, standardizeVecZ, fitMethodVecZ, predictMethodVecZ, ...
            'VariableNames', allResultFields(1:nHyperparameterColumns));

        metricTable = array2table(cvMetricsMat, 'VariableNames', resultFields);
        allResults  = [hyperparameterTable, metricTable];

        if ~ismember('Mean_m', allResults.Properties.VariableNames)
            error('The GPR CV results table must contain a variable named Mean_m.');
        end

        % =======================================
        % Best hyperparameters from CV
        % =======================================
        meanErrors = allResults.Mean_m;
        validCandidates = find(~isnan(meanErrors));

        if isempty(validCandidates)
            error('No valid CV result was found. All Mean_m values are NaN.');
        end

        [~, localBestIdx] = min(meanErrors(validCandidates));
        bestIdx = validCandidates(localBestIdx);

        bestParameters = allResults(bestIdx, 1:nHyperparameterColumns);

        % =======================================
        % Final model trained with full training set
        % =======================================
        finalSeedOffset = 2000000 + bestIdx * 1000;

        [bestX, bestY, bestZ] = trainXyzFitrgpModels( ...
            inputTraining, outputTraining, ...
            basisVecX(bestIdx), basisVecY(bestIdx), basisVecZ(bestIdx), ...
            kernelVecX(bestIdx), kernelVecY(bestIdx), kernelVecZ(bestIdx), ...
            standardizeVecX(bestIdx), standardizeVecY(bestIdx), standardizeVecZ(bestIdx), ...
            fitMethodVecX(bestIdx), fitMethodVecY(bestIdx), fitMethodVecZ(bestIdx), ...
            predictMethodVecX(bestIdx), predictMethodVecY(bestIdx), predictMethodVecZ(bestIdx), ...
            opt, true, finalSeedOffset);

        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        % =======================================
        % Final test-set evaluation
        % =======================================
        [testEstimations, computationalTimes] = evaluateFinalXyzGprModel( ...
            bestX, bestY, bestZ, inputTest, opt.measureComputationalTime);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';

        if numel(testSummary) ~= nSummaryColumns
            error('Final computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                numel(testSummary), nSummaryColumns);
        end

        bestResult = array2table( ...
            [testSummary, mean(computationalTimes, 'omitnan'), std(computationalTimes, 'omitnan')], ...
            'VariableNames', resultFields);

        % =======================================
        % Results structure
        % =======================================
        resultsStructure = struct();
        resultsStructure.catalog.basisFunction = basisFunctionList;
        resultsStructure.catalog.kernelFunction = kernelFunctionList;
        resultsStructure.catalog.standardize = standardizeList;
        resultsStructure.catalog.fitMethod = fitMethodList;
        resultsStructure.catalog.predictMethod = predictMethodList;
        resultsStructure.headers = allResultFields;
        resultsStructure.optionsUsed = opt;
        resultsStructure.cvFoldId = foldId;
        resultsStructure.comboStatus = vertcat(rowsStatus{:});
        resultsStructure.selectedCvIndex = bestIdx;
        resultsStructure.selectedCvRow = allResults(bestIdx, :);
        resultsStructure.bestModels = struct('xModel', bestX, 'yModel', bestY, 'zModel', bestZ);
        resultsStructure.finalComputationalTimes_s = computationalTimes;

    catch ME
         disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end
end

% =======================================
% Aux functions
% =======================================

% =======================================
% Options
function opt = normalizeGprOptions(optimizationOptions, nTrainingSamples)

    opt = struct();

    opt.completeSearch = getfieldwithdefault(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault(optimizationOptions, 'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault(optimizationOptions, 'measureComputationalTime', false);
    opt.showLog = getfieldwithdefault(optimizationOptions, 'showLog', false);

    if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
        opt.kFolds = optimizationOptions.kFolds;
    elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
        opt.kFolds = optimizationOptions.kFold;
    else
        opt.kFolds = 5;
    end

    validateattributes(opt.kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.kFolds');
    opt.kFolds = min(opt.kFolds, nTrainingSamples);

    if isfield(optimizationOptions, 'bayesoptKFolds') && ~isempty(optimizationOptions.bayesoptKFolds)
        opt.bayesoptKFolds = optimizationOptions.bayesoptKFolds;
    elseif isfield(optimizationOptions, 'kfold') && ~isempty(optimizationOptions.kfold)
        opt.bayesoptKFolds = optimizationOptions.kfold;
    else
        opt.bayesoptKFolds = 5;
    end

    validateattributes(opt.bayesoptKFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.bayesoptKFolds');

    opt.acquisitionFunctionName = getfieldwithdefault(optimizationOptions, ...
        'acquisitionFunctionName', 'expected-improvement-plus');
    opt.verbose = getfieldwithdefault(optimizationOptions, 'verbose', 0);
    opt.showPlots = getfieldwithdefault(optimizationOptions, 'showPlots', false);
    opt.maxTime = getfieldwithdefault(optimizationOptions, 'maxTime', 5);
    opt.maxObjectiveEvaluations = getfieldwithdefault(optimizationOptions, 'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault(optimizationOptions, 'rngSeed', []);
    opt.maxCombinations = getfieldwithdefault(optimizationOptions, 'maxCombinations', 1e6);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    if isfield(optimizationOptions, 'gprOptimizeHyperparameters') && ~isempty(optimizationOptions.gprOptimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.gprOptimizeHyperparameters);
    elseif isfield(optimizationOptions, 'optimizeHyperparameters') && ~isempty(optimizationOptions.optimizeHyperparameters)
        opt.gprOptimizeHyperparameters = string(optimizationOptions.optimizeHyperparameters);
    else
        opt.gprOptimizeHyperparameters = "Sigma";
    end

    opt.gprOptimizeHyperparameters = opt.gprOptimizeHyperparameters(:).';
    validateGprHpoList(opt.gprOptimizeHyperparameters);
end

% =======================================
% Input validation
function validateXyzInputs_gpr(inputTraining, inputTest, outputTraining, outputTest)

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

% =======================================
% K-fold generation
function foldId = createKFoldGroups_gpr(nSamples, kFolds, rngSeed)

    if ~isempty(rngSeed)
        oldRngState = rng;
        cleanupObj = onCleanup(@() rng(oldRngState)); %#ok<NASGU>
        rng(rngSeed, 'twister');
    end

    shuffledIndices = randperm(nSamples);
    foldId = zeros(nSamples, 1);

    baseFoldSize = floor(nSamples / kFolds);
    remainder = mod(nSamples, kFolds);

    startIdx = 1;

    for foldIdx = 1:kFolds
        thisFoldSize = baseFoldSize + double(foldIdx <= remainder);
        stopIdx = startIdx + thisFoldSize - 1;
        foldId(shuffledIndices(startIdx:stopIdx)) = foldIdx;
        startIdx = stopIdx + 1;
    end
end

% =======================================
% Model training
function [xModel, yModel, zModel] = trainXyzFitrgpModels( ...
    inputTraining, outputTraining, ...
    basisX, basisY, basisZ, ...
    kernelX, kernelY, kernelZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    fitMethodX, fitMethodY, fitMethodZ, ...
    predictMethodX, predictMethodY, predictMethodZ, ...
    opt, isFinalStage, seedOffset)

    xModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 1), ...
        basisX, kernelX, standardizeX, fitMethodX, predictMethodX, ...
        opt, isFinalStage, seedOffset + 1);

    yModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 2), ...
        basisY, kernelY, standardizeY, fitMethodY, predictMethodY, ...
        opt, isFinalStage, seedOffset + 2);

    zModel = trainOneFitrgpModel( ...
        inputTraining, outputTraining(:, 3), ...
        basisZ, kernelZ, standardizeZ, fitMethodZ, predictMethodZ, ...
        opt, isFinalStage, seedOffset + 3);
end

% =======================================
% One-coordinate model training
function model = trainOneFitrgpModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    basisFunction, kernelFunction, standardizeFlag, fitMethod, predictMethod, ...
    opt, isFinalStage, seedOffset)

    if ~isempty(opt.rngSeed)
        rng(opt.rngSeed + seedOffset, 'twister');
    end

    commonArgs = { ...
        'BasisFunction', char(basisFunction), ...
        'KernelFunction', char(kernelFunction), ...
        'Standardize', logical(standardizeFlag), ...
        'FitMethod', char(fitMethod), ...
        'PredictMethod', char(predictMethod)};

    hpoList = getCompatibleGprHpoList(opt.gprOptimizeHyperparameters, kernelFunction);

    if opt.optimizeRemainingHyperparameters && ~isempty(hpoList) && size(inputTraining, 1) >= 2

        optBayes = makeBayesoptOptions(opt, size(inputTraining, 1), isFinalStage);

        model = fitrgp( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            commonArgs{:}, ...
            'OptimizeHyperparameters', cellstr(hpoList), ...
            'HyperparameterOptimizationOptions', optBayes);

    else

        model = fitrgp( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            commonArgs{:});
    end
end

% =======================================
% GPR hyperparameter validation
function validateGprHpoList(hpoList)

    hpoLower = lower(string(hpoList));

    if any(hpoLower == "all")
        error(['Do not use "all" for optimizationOptions.gprOptimizeHyperparameters here, ', ...
               'because it can override hyperparameters controlled by the outer grid.']);
    end

    forbidden = ["basisfunction", "kernelfunction", "standardize"];

    if any(ismember(hpoLower, forbidden))
        error(['Do not include BasisFunction, KernelFunction, or Standardize in ', ...
               'optimizationOptions.gprOptimizeHyperparameters when they are selected by the outer grid.']);
    end
end

% =======================================
% GPR hyperparameter compatibility
function hpoList = getCompatibleGprHpoList(hpoList, kernelFunction)

    hpoList = string(hpoList);
    hpoList = hpoList(:).';
    hpoLower = lower(hpoList);

    if any(hpoLower == "auto")
        hpoList = "Sigma";
        hpoLower = lower(hpoList);
    end

    if any(hpoLower == "none")
        hpoList = string.empty(1, 0);
        return;
    end

    if startsWith(lower(string(kernelFunction)), "ard")
        hpoList(hpoLower == "kernelscale") = [];
    end
end

% =======================================
% Bayesian optimization options
function optBayes = makeBayesoptOptions(opt, nSamples, isFinalStage)

    innerKFolds = min(opt.bayesoptKFolds, nSamples);

    timeMultiplier = 1;
    if isFinalStage
        timeMultiplier = opt.finalTrainingTimeMultiplier;
    end

    optBayes = struct();
    optBayes.Optimizer = 'bayesopt';
    optBayes.AcquisitionFunctionName = char(opt.acquisitionFunctionName);
    optBayes.Verbose = opt.verbose;
    optBayes.ShowPlots = logical(opt.showPlots) && logical(isFinalStage);
    optBayes.MaxTime = opt.maxTime * timeMultiplier;
    optBayes.UseParallel = logical(opt.useParallel) && logical(isFinalStage);

    if ~isempty(opt.maxObjectiveEvaluations)
        optBayes.MaxObjectiveEvaluations = opt.maxObjectiveEvaluations * timeMultiplier;
    end

    if innerKFolds >= 2
        optBayes.CVPartition = cvpartition(nSamples, 'KFold', innerKFolds);
    end
end

% =======================================
% Final model evaluation
function [estimations, computationalTimes] = evaluateFinalXyzGprModel( xModel, yModel, zModel, inputTest, measureComputationalTime)

    nTest = size(inputTest, 1);

    if measureComputationalTime

        estimations = zeros(nTest, 3);
        computationalTimes = nan(nTest, 1);

        for testIdx = 1:nTest
            f = @() estimatePositionUsingXyzMachineLearningBasedModels( ...
                xModel, yModel, zModel, inputTest(testIdx, :));

            computationalTimes(testIdx) = timeit(f);
            estimations(testIdx, :) = f();
        end

    else

        estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
            xModel, yModel, zModel, inputTest);

        computationalTimes = nan(nTest, 1);
    end
end

% =======================================
% Generic field getter
function val = getfieldwithdefault(s, name, defaultVal)

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

% =======================================
% Gaussian Process hyperparameters
function hyperparameters = getGaussianProcessHyperparameters()

    % =======================================
    % Metadata
    % =======================================
    hyperparameters.hyperparameterList = [ ...
        "BasisFunction", "KernelFunction", "Standardize", "FitMethod", "PredictMethod", ...
        "KernelParameters", "Sigma", "ActiveSetSize", "ActiveSetMethod"];
    hyperparameters.hyperparameterList_optimizationType = [3 3 3 3 3 2 2 2 2];

    % =======================================
    % Results table
    % =======================================
    hyperparameters.allResultsTableFields = { ...
        'X_BasisFunction', 'X_KernelFunction', 'X_Standardize', 'X_FitMethod', 'X_PredictMethod', ...
        'Y_BasisFunction', 'Y_KernelFunction', 'Y_Standardize', 'Y_FitMethod', 'Y_PredictMethod', ...
        'Z_BasisFunction', 'Z_KernelFunction', 'Z_Standardize', 'Z_FitMethod', 'Z_PredictMethod', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    % =======================================
    % Complete search space
    % =======================================
    hyperparameters.basisFunction.completeRange = ["none", "constant", "linear", "pureQuadratic"];
    hyperparameters.kernelFunction.completeRange = [ ...
        "squaredexponential", "matern32", "matern52", "exponential", ...
        "rationalquadratic", "ardmatern32", "ardmatern52", "ardsquaredexponential"];
    hyperparameters.standardize.completeRange = [true, false];
    hyperparameters.fitMethod.completeRange = ["none", "exact", "sd", "sr", "fic"];
    hyperparameters.predictMethod.completeRange = ["exact", "bcd", "sd", "sr", "fic"];

    % =======================================
    % Reduced search space
    % =======================================
    hyperparameters.basisFunction.reducedRange = ["none", "constant", "linear"];
    hyperparameters.kernelFunction.reducedRange = "squaredexponential";
    hyperparameters.standardize.reducedRange = true;
    hyperparameters.fitMethod.reducedRange = "exact";
    hyperparameters.predictMethod.reducedRange = "exact";
end


% ====================================================================================================================================================
% B.2) Neural Networks (FeedFordward)

function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution, resultsStructure] = optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZENEURALNETWORKFINGERPRINTINGPOSITIONING
% Tune neural-network fingerprinting-positioning models using k-fold
% cross-validation over the training data only. The independent test set is
% used only after selecting the hyperparameters.

    try

        % =======================================
        % Initialization and default options
        % =======================================
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        nTrainingSamples = size(inputTraining, 1);
        validateXyzInputs_nn(inputTraining, inputTest, outputTraining, outputTest);

        opt = normalizeNeuralNetworkOptions(optimizationOptions, nTrainingSamples);
        hyperparameters = getNeuralNetworkHyperparameters();

        % =======================================
        % Hyperparameter grid
        % =======================================
        if opt.completeSearch
            activationFunctionList = hyperparameters.activationFunction.completeRange;
            standardizeList        = hyperparameters.standardize.completeRange;
        else
            activationFunctionList = hyperparameters.activationFunction.reducedRange;
            standardizeList        = hyperparameters.standardize.reducedRange;
        end

        activationFunctionList = string(activationFunctionList(:));
        standardizeList        = logical(standardizeList(:));

        if isempty(activationFunctionList)
            error('The neural-network activation-function list is empty.');
        end

        if isempty(standardizeList)
            error('The neural-network standardize list is empty.');
        end

        nAct = numel(activationFunctionList);
        nStd = numel(standardizeList);

        if opt.allowXYZvariability

            [actIdxX, actIdxY, actIdxZ, stdIdxX, stdIdxY, stdIdxZ] = ndgrid( ...
                1:nAct, 1:nAct, 1:nAct, 1:nStd, 1:nStd, 1:nStd);

            activationVecX = activationFunctionList(actIdxX(:));
            activationVecY = activationFunctionList(actIdxY(:));
            activationVecZ = activationFunctionList(actIdxZ(:));

            standardizeVecX = standardizeList(stdIdxX(:));
            standardizeVecY = standardizeList(stdIdxY(:));
            standardizeVecZ = standardizeList(stdIdxZ(:));

        else

            [actIdx, stdIdx] = ndgrid(1:nAct, 1:nStd);

            activationVecX = activationFunctionList(actIdx(:));
            activationVecY = activationVecX;
            activationVecZ = activationVecX;

            standardizeVecX = standardizeList(stdIdx(:));
            standardizeVecY = standardizeVecX;
            standardizeVecZ = standardizeVecX;
        end

        nComb = numel(activationVecX);

        allResultFields = hyperparameters.allResultsTableFields;
        if isstring(allResultFields)
            allResultFields = cellstr(allResultFields);
        end

        nHyperparameterColumns = 6;
        nTimingColumns         = 2;
        nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns - nTimingColumns;

        if nSummaryColumns <= 0
            error('Invalid neural-network results table schema.');
        end

        resultFields = allResultFields(nHyperparameterColumns + 1:end);

        % =======================================
        % K-fold generation over training data
        % =======================================
        foldId = createKFoldGroups_nn(nTrainingSamples, opt.kFolds, opt.rngSeed);

        % =======================================
        % MAIN LOOP with parallel computing
        % =======================================
        ITConst   = parallel.pool.Constant(inputTraining);
        OTConst   = parallel.pool.Constant(outputTraining);
        foldConst = parallel.pool.Constant(foldId);
        optConst  = parallel.pool.Constant(opt);

        rowsMetrics = cell(nComb, 1);
        rowsStatus  = cell(nComb, 1);

        parfor idx = 1:nComb 

            inputTraining_i  = ITConst.Value;
            outputTraining_i = OTConst.Value;
            foldId_i         = foldConst.Value;
            opt_i            = optConst.Value;

            activationX = activationVecX(idx);
            activationY = activationVecY(idx);
            activationZ = activationVecZ(idx);

            standardizeX = standardizeVecX(idx);
            standardizeY = standardizeVecY(idx);
            standardizeZ = standardizeVecZ(idx);

            try
                foldSummaries = nan(opt_i.kFolds, nSummaryColumns);

                % =======================================
                % Cross-validation over training data
                % =======================================
                for foldIdx = 1:opt_i.kFolds

                    validationMask = (foldId_i == foldIdx);
                    trainingMask   = ~validationMask;

                    inputFoldTraining  = inputTraining_i(trainingMask, :);
                    outputFoldTraining = outputTraining_i(trainingMask, :);

                    inputValidation    = inputTraining_i(validationMask, :);
                    outputValidation   = outputTraining_i(validationMask, :);

                    seedOffset = 1000000 + idx * 1000 + foldIdx * 10;

                    [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
                        inputFoldTraining, outputFoldTraining, ...
                        activationX, activationY, activationZ, ...
                        standardizeX, standardizeY, standardizeZ, ...
                        opt_i, false, seedOffset);

                    estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
                        xModel, yModel, zModel, inputValidation);

                    errStats = computePositioningError(estimations, outputValidation);
                    currentSummary = errStats.summary(:).';

                    if numel(currentSummary) ~= nSummaryColumns
                        error('computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                            numel(currentSummary), nSummaryColumns);
                    end

                    foldSummaries(foldIdx, :) = currentSummary;
                end

                cvSummary = mean(foldSummaries, 1, 'omitnan');

                % Timing is intentionally not measured during CV.
                rowsMetrics{idx} = [cvSummary, nan, nan];
                rowsStatus{idx}  = "ok";

            catch comboError

                rowsMetrics{idx} = nan(1, nSummaryColumns + nTimingColumns);
                rowsStatus{idx}  = string(comboError.message);
            end
        end

        % =======================================
        % Results table from cross-validation
        % =======================================
        cvMetricsMat = cell2mat(rowsMetrics);

        hyperparameterTable = table( ...
            activationVecX, standardizeVecX, ...
            activationVecY, standardizeVecY, ...
            activationVecZ, standardizeVecZ, ...
            'VariableNames', allResultFields(1:nHyperparameterColumns));

        metricTable = array2table(cvMetricsMat, 'VariableNames', resultFields);
        allResults  = [hyperparameterTable, metricTable];

        if ~ismember('Mean_m', allResults.Properties.VariableNames)
            error('The neural-network CV results table must contain a variable named Mean_m.');
        end

        % =======================================
        % Best hyperparameters from CV
        % =======================================
        meanErrors = allResults.Mean_m;
        validCandidates = find(~isnan(meanErrors));

        if isempty(validCandidates)
            error('No valid CV result was found. All Mean_m values are NaN.');
        end

        [~, localBestIdx] = min(meanErrors(validCandidates));
        bestIdx = validCandidates(localBestIdx);

        bestParameters = allResults(bestIdx, 1:nHyperparameterColumns);

        % =======================================
        % Final model trained with full training set
        % =======================================
        finalSeedOffset = 2000000 + bestIdx * 1000;

        [bestX, bestY, bestZ] = trainXyzFitrnetModels( ...
            inputTraining, outputTraining, ...
            activationVecX(bestIdx), activationVecY(bestIdx), activationVecZ(bestIdx), ...
            standardizeVecX(bestIdx), standardizeVecY(bestIdx), standardizeVecZ(bestIdx), ...
            opt, true, finalSeedOffset);

        bestModel = @(inputQuery) estimatePositionUsingXyzMachineLearningBasedModels( ...
            bestX, bestY, bestZ, inputQuery);

        % =======================================
        % Final test-set evaluation
        % =======================================
        [testEstimations, computationalTimes] = evaluateFinalXyzNeuralNetworkModel( ...
            bestX, bestY, bestZ, inputTest, opt.measureComputationalTime);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);
        testSummary = bestErrorDistribution.summary(:).';

        if numel(testSummary) ~= nSummaryColumns
            error('Final computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                numel(testSummary), nSummaryColumns);
        end

        bestResult = array2table( ...
            [testSummary, mean(computationalTimes, 'omitnan'), std(computationalTimes, 'omitnan')], ...
            'VariableNames', resultFields);

        % =======================================
        % Results structure
        % =======================================
        resultsStructure = struct();
        resultsStructure.catalog.activations = activationFunctionList;
        resultsStructure.catalog.standardize = standardizeList;
        resultsStructure.headers = allResultFields;
        resultsStructure.optionsUsed = opt;
        resultsStructure.cvFoldId = foldId;
        resultsStructure.comboStatus = vertcat(rowsStatus{:});
        resultsStructure.selectedCvIndex = bestIdx;
        resultsStructure.selectedCvRow = allResults(bestIdx, :);
        resultsStructure.bestModels = struct('xModel', bestX, 'yModel', bestY, 'zModel', bestZ);
        resultsStructure.finalComputationalTimes_s = computationalTimes;
        resultsStructure.layerSizesLog = makeLayerSizesLog(bestX, bestY, bestZ);

    catch ERROR
        if exist('showErrorMessage', 'file') == 2
            showErrorMessage(ERROR);
        else
            warning('%s', getReport(ERROR, 'extended', 'hyperlinks', 'off'));
        end
        rethrow(ERROR);
    end
end

% =======================================
% Aux functions
% =======================================

% =======================================
% Options
function opt = normalizeNeuralNetworkOptions(optimizationOptions, nTrainingSamples)

    opt = struct();

    opt.completeSearch = getfieldwithdefault_nn(optimizationOptions, 'completeSearch', false);
    opt.allowXYZvariability = getfieldwithdefault_nn(optimizationOptions, 'allowXYZvariability', false);
    opt.measureComputationalTime = getfieldwithdefault_nn(optimizationOptions, 'measureComputationalTime', false);

    if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
        opt.kFolds = optimizationOptions.kFolds;
    elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
        opt.kFolds = optimizationOptions.kFold;
    else
        opt.kFolds = 5;
    end

    validateattributes(opt.kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.kFolds');
    opt.kFolds = min(opt.kFolds, nTrainingSamples);

    if isfield(optimizationOptions, 'bayesoptKFolds') && ~isempty(optimizationOptions.bayesoptKFolds)
        opt.bayesoptKFolds = optimizationOptions.bayesoptKFolds;
    elseif isfield(optimizationOptions, 'kfold') && ~isempty(optimizationOptions.kfold)
        opt.bayesoptKFolds = optimizationOptions.kfold;
    else
        opt.bayesoptKFolds = 5;
    end

    validateattributes(opt.bayesoptKFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, ...
        mfilename, 'optimizationOptions.bayesoptKFolds');

    opt.acquisitionFunctionName = getfieldwithdefault_nn(optimizationOptions, ...
        'acquisitionFunctionName', 'expected-improvement-plus');
    opt.verbose = getfieldwithdefault_nn(optimizationOptions, 'verbose', 0);
    opt.showPlots = getfieldwithdefault_nn(optimizationOptions, 'showPlots', false);
    opt.trainingTime = getfieldwithdefault_nn(optimizationOptions, 'trainingTime', 60);
    opt.maxObjectiveEvaluations = getfieldwithdefault_nn(optimizationOptions, 'maxObjectiveEvaluations', []);
    opt.useParallel = getfieldwithdefault_nn(optimizationOptions, 'useParallel', false);
    opt.rngSeed = getfieldwithdefault_nn(optimizationOptions, 'rngSeed', []);
    opt.finalTrainingTimeMultiplier = 4;

    opt.optimizeRemainingHyperparameters = getfieldwithdefault_nn(optimizationOptions, ...
        'optimizeRemainingHyperparameters', true);

    opt.nnetOptimizeHyperparameters = getfieldwithdefault_nn(optimizationOptions, ...
        'nnetOptimizeHyperparameters', ["Lambda", "LayerSizes"]);
    opt.nnetOptimizeHyperparameters = string(opt.nnetOptimizeHyperparameters);
    opt.nnetOptimizeHyperparameters = opt.nnetOptimizeHyperparameters(:).';

    opt.maxTime = 5;

    validateNeuralNetworkHpoList(opt.nnetOptimizeHyperparameters);
end

% =======================================
% Input validation
function validateXyzInputs_nn(inputTraining, inputTest, outputTraining, outputTest)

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

% =======================================
% K-fold generation
function foldId = createKFoldGroups_nn(nSamples, kFolds, rngSeed)

    if ~isempty(rngSeed)
        oldRngState = rng;
        cleanupObj = onCleanup(@() rng(oldRngState)); 
        rng(rngSeed, 'twister');
    end

    shuffledIndices = randperm(nSamples);
    foldId = zeros(nSamples, 1);

    baseFoldSize = floor(nSamples / kFolds);
    remainder = mod(nSamples, kFolds);

    startIdx = 1;

    for foldIdx = 1:kFolds
        thisFoldSize = baseFoldSize + double(foldIdx <= remainder);
        stopIdx = startIdx + thisFoldSize - 1;
        foldId(shuffledIndices(startIdx:stopIdx)) = foldIdx;
        startIdx = stopIdx + 1;
    end
end

% =======================================
% Model training
function [xModel, yModel, zModel] = trainXyzFitrnetModels( ...
    inputTraining, outputTraining, ...
    activationX, activationY, activationZ, ...
    standardizeX, standardizeY, standardizeZ, ...
    opt, isFinalStage, seedOffset)

    xModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 1), ...
        activationX, standardizeX, opt, isFinalStage, seedOffset + 1);

    yModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 2), ...
        activationY, standardizeY, opt, isFinalStage, seedOffset + 2);

    zModel = trainOneFitrnetModel( ...
        inputTraining, outputTraining(:, 3), ...
        activationZ, standardizeZ, opt, isFinalStage, seedOffset + 3);
end

% =======================================
% One-coordinate model training
function model = trainOneFitrnetModel( ...
    inputTraining, outputTrainingSingleCoordinate, ...
    activationFunction, standardizeFlag, opt, isFinalStage, seedOffset)

    if ~isempty(opt.rngSeed)
        rng(opt.rngSeed + seedOffset, 'twister');
    end

    if opt.optimizeRemainingHyperparameters && ~isempty(opt.nnetOptimizeHyperparameters) && size(inputTraining, 1) >= 2

        optBayes = makeBayesoptOptions(opt, size(inputTraining, 1), isFinalStage);

        model = fitrnet( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            'Activations', char(activationFunction), ...
            'Standardize', logical(standardizeFlag), ...
            'OptimizeHyperparameters', cellstr(opt.nnetOptimizeHyperparameters), ...
            'HyperparameterOptimizationOptions', optBayes);

    else

        model = fitrnet( ...
            inputTraining, outputTrainingSingleCoordinate, ...
            'Activations', char(activationFunction), ...
            'Standardize', logical(standardizeFlag));
    end
end

% =======================================
% Neural-network hyperparameter validation
function validateNeuralNetworkHpoList(hpoList)

    selected = lower(string(hpoList));
    forbidden = ["activations", "standardize"];

    if any(ismember(selected, forbidden))
        error(['Do not include Activations or Standardize in optimizationOptions.nnetOptimizeHyperparameters ', ...
               'when they are selected by the outer grid.']);
    end

    if any(selected == "auto")
        error(['Do not use optimizationOptions.nnetOptimizeHyperparameters="auto" here, because it can override ', ...
               'Activations and Standardize, which are selected by the outer grid.']);
    end
end

% =======================================
% Bayesian optimization options
function optBayes = makeBayesoptOptions_nn(opt, nSamples, isFinalStage)

    innerKFolds = min(opt.bayesoptKFolds, nSamples);

    timeMultiplier = 1;
    if isFinalStage
        timeMultiplier = opt.finalTrainingTimeMultiplier;
    end

    optBayes = struct();
    optBayes.Optimizer = 'bayesopt';
    optBayes.AcquisitionFunctionName = char(opt.acquisitionFunctionName);
    optBayes.Verbose = opt.verbose;
    optBayes.ShowPlots = logical(opt.showPlots) && logical(isFinalStage);
    optBayes.MaxTime = opt.trainingTime * timeMultiplier;
    optBayes.UseParallel = logical(opt.useParallel) && logical(isFinalStage);

    if ~isempty(opt.maxObjectiveEvaluations)
        optBayes.MaxObjectiveEvaluations = opt.maxObjectiveEvaluations * timeMultiplier;
    end

    if innerKFolds >= 2
        optBayes.CVPartition = cvpartition(nSamples, 'KFold', innerKFolds);
    end
end

% =======================================
% Final model evaluation
function [estimations, computationalTimes] = evaluateFinalXyzNeuralNetworkModel( ...
    xModel, yModel, zModel, inputTest, measureComputationalTime)

    nTest = size(inputTest, 1);

    if measureComputationalTime

        estimations = zeros(nTest, 3);
        computationalTimes = nan(nTest, 1);

        for testIdx = 1:nTest
            f = @() estimatePositionUsingXyzMachineLearningBasedModels( ...
                xModel, yModel, zModel, inputTest(testIdx, :));

            computationalTimes(testIdx) = timeit(f);
            estimations(testIdx, :) = f();
        end

    else

        estimations = estimatePositionUsingXyzMachineLearningBasedModels( ...
            xModel, yModel, zModel, inputTest);

        computationalTimes = nan(nTest, 1);
    end
end

% =======================================
% Layer-size logging
function layerSizesLog = makeLayerSizesLog(xModel, yModel, zModel)

    models = {xModel, yModel, zModel};
    coords = {'x', 'y', 'z'};

    layerSizesLog = repmat(struct('coord', '', 'layerSizes', []), 3, 1);

    for idx = 1:3
        layerSizesLog(idx).coord = coords{idx};

        if isprop(models{idx}, 'LayerSizes')
            layerSizesLog(idx).layerSizes = models{idx}.LayerSizes;
        else
            layerSizesLog(idx).layerSizes = [];
        end
    end
end

% =======================================
% Generic field getter
function val = getfieldwithdefault_nn(s, name, defaultVal)

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

% =======================================
% Neural-network hyperparameters
function hyperparameters = getNeuralNetworkHyperparameters()

    % =======================================
    % Metadata
    % =======================================
    hyperparameters.hyperparameterList = ["activationFunction", "standardization", "Lambda", "LayerSizes"];
    hyperparameters.hyperparameterList_optimizationType = [3 3 2 2];

    % =======================================
    % Results table
    % =======================================
    hyperparameters.allResultsTableFields = { ...
        'xActivationFunction', 'xStandardize', ...
        'yActivationFunction', 'yStandardize', ...
        'zActivationFunction', 'zStandardize', ...
        'Pct50_m', 'Pct90_m', 'Pct99_m', 'Mean_m', 'Std_m', 'MeanTime_s', 'StdTime_s'};

    % =======================================
    % Complete search space
    % =======================================
    hyperparameters.activationFunction.completeRange = ["relu", "tanh", "sigmoid", "none"];
    hyperparameters.standardize.completeRange = [true, false];

    % =======================================
    % Reduced search space
    % =======================================
    hyperparameters.activationFunction.reducedRange = ["relu", "tanh"];
    hyperparameters.standardize.reducedRange = true;
end


% ====================================================================================================================================================
% B.3) Support Vector Regressions

function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = optimizeSvmFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
%OPTIMIZESVMFINGERPRINTINGPOSITIONING Search for the best SVM model(s) for fingerprinting-based positioning.
%
% This routine trains three SVM regression models (for x, y, z) and evaluates
% them on a test set to minimize positioning error. It supports two modes:
%
%   1) completeSearch=true  :
%        You explicitly enumerate (KernelFunction, Standardize) per axis (x/y/z),
%        while letting Bayesian optimization tune BoxConstraint, Epsilon and
%        KernelScale for each axis.
%
%   2) completeSearch=false :
%        One-shot Bayesian optimization where KernelFunction, Standardize,
%        BoxConstraint, Epsilon and KernelScale are all tuned automatically
%        (independently for each axis).
%
% Syntax:
%   [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = ...
%       optimizeSvmFingerprintingPositioning(trainX, trainY, testX, testY, optimizationOptions)
%
% Inputs:
%   inputTraining   : Ntrain-by-D feature matrix (e.g., RSSI, magnetometer, …).
%   outputTraining  : Ntrain-by-3 matrix of ground-truth coordinates [x y z].
%   inputTest       : Ntest-by-D feature matrix for evaluation.
%   outputTest      : Ntest-by-3 matrix of ground-truth coordinates [x y z].
%   optimizationOptions : struct with optional fields (defaults in brackets):
%       .completeSearch        [false]  % If true, enumerate KernelFunction/Standardize grids
%       .allowXYZvariability   [true]   % If false, force same (KernelFunction,Standardize) for x,y,z
%       .measureComputationalTime [false]% If true, measure per-sample inference time (ms)
%       .kFolds                [10]     % CV folds for hyperparameter optimization
%       .maxTime               [120]    % MaxTime (seconds) for Bayesian optimization (per axis)
%       .maxObjectiveEvaluations [30]   % Budget for Bayesian optimization (per axis)
%       .acquisitionFunctionName ['expected-improvement-plus'] % BO acquisition
%       .useParallel           [false]  % UseParallel for hyperparameter optimization
%       .rngSeed               [1]      % RNG seed for reproducibility
%       .showPlots             [false]  % Show Bayesian optimization plots
%       .verbose               [0]      % 0,1,2
%
% Outputs:
%   allResults : table with one row per evaluated configuration and columns:
%       xKernel, xKernelScale, xBoxConstraint, xEpsilon, xStandardize,
%       yKernel, yKernelScale, yBoxConstraint, yEpsilon, yStandardize,
%       zKernel, zKernelScale, zBoxConstraint, zEpsilon, zStandardize,
%       MeanError, StdError, MeanTimeMs, StdTimeMs
%
%   bestResult : 1x4 numeric vector = [MeanError, StdError, MeanTimeMs, StdTimeMs]
%   bestModel  : function handle @(X) -> N-by-3 estimates using the best {x,y,z} models
%   bestParameters : struct with fields x,y,z, each containing:
%       .KernelFunction, .KernelScale, .BoxConstraint, .Epsilon, .Standardize
%   bestErrorDistribution : struct returned by computePositioningError() for the best model
%
% Notes
%   • We assume computePositioningError(...) returns a struct with a field
%     'summary' whose first two elements are [meanError, stdError].
%   • Fingerprinting usually benefits from feature scaling; letting BO decide
%     Standardize (or enforcing it) typically stabilizes training.
%

try

    %% Project definitions and constants
    defs = getConstants();
    if ~isfield(optimizationOptions, 'completeSearch')
       optimizationOptions.completeSearch = false;
    end
    if ~isfield(optimizationOptions, 'measureComputationalTime')
       optimizationOptions.measureComputationalTime = false;
    end

    
    if nargin < 5 || isempty(optimizationOptions), optimizationOptions = struct; end
    opt = setDefaultOptions(optimizationOptions);

    validateInputs(inputTraining, outputTraining, inputTest, outputTest);

    rng(opt.rngSeed, 'twister'); % reproducibility

    %% Define hyperparameter grid and prepare PARFOR constants
    % Choose between 'complete' or 'reduced' grids as defined in GETCONSTANTS()
    if (optimizationOptions.completeSearch)
       kernelFunctionList  = defs.fingerprintingAlgorithms.svm.kernelFunction.completeRange;
       standardizeList     = defs.fingerprintingAlgorithms.svm.standardization.completeRange;
    else
       kernelFunctionList  = defs.fingerprintingAlgorithms.svm.kernelFunction.reducedRange;
       standardizeList     = defs.fingerprintingAlgorithms.svm.standardization.reducedRange;
    end

    if (optimizationOptions.allowXYZvariability)
        % Create flattened list of all h (KernelFunc, standardize)
        [kernelFunctionListGridX,kernelFunctionListGridY,kernelFunctionListGridZ,...
            standardizeListGridX,standardizeListGridY,standardizeListGridZ] = ndgrid(kernelFunctionList,kernelFunctionList,kernelFunctionList, ...
                                                            standardizeList,standardizeList,standardizeList);
        kernelFunctionListVecX = kernelFunctionListGridX(:);
        kernelFunctionListVecY = kernelFunctionListGridY(:);
        kernelFunctionListVecZ = kernelFunctionListGridZ(:);
        standardizeListGridX = standardizeListGridX(:);
        standardizeListGridY = standardizeListGridY(:);
        standardizeListGridZ = standardizeListGridZ(:);
        nComb                 = numel(kernelFunctionListVecX);
        models = repmat(struct('x',[],'y',[],'z',[]), nComb, 1);  
    else
        % Create flattened list of all h (KernelFunc, standardize)
        [kernelFunctionListGrid,standardizeListGrid] = ndgrid(kernelFunctionList,standardizeList);
        kernelFunctionListVecX = kernelFunctionListGrid(:);
        kernelFunctionListVecY = kernelFunctionListGrid(:);
        kernelFunctionListVecZ = kernelFunctionListGrid(:);
        standardizeListGridX   = standardizeListGrid(:);
        standardizeListGridY   = standardizeListGrid(:);
        standardizeListGridZ   = standardizeListGrid(:);
        nComb                  = numel(kernelFunctionListVecX);
        models = repmat(struct('x',[],'y',[],'z',[]), nComb, 1);  
    end

    % Efficiently broadcast large inputs to workers via PARALLEL.POOL.CONSTANT.
    ITConst = parallel.pool.Constant(inputTraining);
    OTConst = parallel.pool.Constant(outputTraining);
    XTestC  = parallel.pool.Constant(inputTest);
    YTestC  = parallel.pool.Constant(outputTest);
    optionC = parallel.pool.Constant(optimizationOptions.measureComputationalTime);
    
    % Each PARFOR iteration will write exactly one numeric row here.
    rows_numeric = cell(nComb,1);
    rows_string  = cell(nComb,1);

    % MAIN LOOP
    parfor idx = 1:nComb

        % Read per‑worker constants (cheap).
        inputTraining_i          = ITConst.Value;
        outputTraining_i         = OTConst.Value;
        inputTest_i              = XTestC.Value;
        outputTest_i             = YTestC.Value;
        measureComputationalTime = optionC.Value;

        % Hyperparameters
        kernelFunctionX = kernelFunctionListVecX(idx);
        kernelFunctionY = kernelFunctionListVecY(idx);
        kernelFunctionZ = kernelFunctionListVecZ(idx);
        standardizeX    = standardizeListGridX(idx);
        standardizeY    = standardizeListGridY(idx);
        standardizeZ    = standardizeListGridZ(idx);

        % CV partition for the BO objective
        c = cvpartition(size(inputTraining_i,1), 'KFold', opt.kFolds);
    
        % Common BO options
        hoOpts = struct( ...
            'CVPartition', c, ...
            'AcquisitionFunctionName', opt.acquisitionFunctionName, ...
            'MaxObjectiveEvaluations', opt.maxObjectiveEvaluations, ...
            'MaxTime', opt.maxTime, ...
            'Verbose', opt.verbose, ...
            'ShowPlots', opt.showPlots, ...
            'UseParallel', opt.useParallel);

        % Train per-axis SVMs
              
        [xMdl, xParams] = trainAxis(inputTraining_i, outputTraining_i(:,1), kernelFunctionX, standardizeX, opt.completeSearch, hoOpts);
        [yMdl, yParams] = trainAxis(inputTraining_i, outputTraining_i(:,2), kernelFunctionY, standardizeY, opt.completeSearch, hoOpts);
        [zMdl, zParams] = trainAxis(inputTraining_i, outputTraining_i(:,3), kernelFunctionZ, standardizeZ, opt.completeSearch, hoOpts);
        
        models(idx).x = xMdl;
        models(idx).y = yMdl;
        models(idx).z = zMdl;

        % Evaluate on test set
        if measureComputationalTime
            % Per-sample timing with tic/toc (avoid timeit in a loop)
            Ntest = size(inputTest,1);
            computationalTimes = zeros(Ntest,1);
            est = zeros(Ntest,3);
            for t = 1:Ntest
                f = @() estimatePositionUsingXyzMachineLearningBasedModels(xMdl, yMdl, zMdl, inputTest_i(t,:));
                est(t,:) = f();
                computationalTimes(t) = timeit(f)*1000;
            end
        else
            % Vectorized prediction (fast path)
            est = estimatePositionUsingXyzMachineLearningBasedModels(xMdl, yMdl, zMdl, inputTest);
            computationalTimes = NaN
        end

        err = computePositioningError(est, outputTest_i);

        % Fill results row
        rows_numeric{idx} =  [xParams.KernelScale xParams.Epsilon xParams.Standardize ...
            yParams.KernelScale yParams.Epsilon yParams.Standardize ...
            zParams.KernelScale zParams.Epsilon zParams.Standardize ...
            err.summary mean(computationalTimes), std(computationalTimes)];
        rows_string{idx}  = [string(xParams.KernelFunction), string(yParams.KernelFunction), string(zParams.KernelFunction)]; 

    end

    %% Convert cell rows -> numeric matrix -> table with canonical headers.
    rows_string = vertcat(rows_string{:});
    rows_numeric = cell2mat(rows_numeric);
        
    allResults = table(rows_string(:,1), rows_numeric(:,1), rows_numeric(:,2), rows_numeric(:,3), ...
        rows_string(:,2), rows_numeric(:,4), rows_numeric(:,5), rows_numeric(:,6), ...
        rows_string(:,3), rows_numeric(:,7), rows_numeric(:,8), rows_numeric(:,9), ...
        rows_numeric(:,10), rows_numeric(:,11), rows_numeric(:,12), rows_numeric(:,13), rows_numeric(:,14),...
        rows_numeric(:,15), rows_numeric(:,16),'VariableNames', defs.fingerprintingAlgorithms.svm.allResultsTableFields);

    %% Search for best results
    [~, bestIdx] = min(allResults.Mean_m);
    if ~isempty(bestIdx) && isfinite(bestIdx)

        % Best result table
        bestResult = allResults(bestIdx,end-6:end);

        % Package best parameters nicely
        bestParameters = allResults(bestIdx,1:end-7);

        % Best Model
        bestX = models(bestIdx).x;
        bestY = models(bestIdx).y;
        bestZ = models(bestIdx).z;
        bestModel = @(X) estimatePositionUsingXyzMachineLearningBasedModels(bestX, bestY, bestZ, X);

        % Error distribution for best model
        estBest = bestModel(inputTest);
        bestErrorDistribution = computePositioningError(estBest, outputTest);
    else
        bestResult = [];
        bestModel  = @(X) [];
        bestParameters = struct('x',[],'y',[],'z',[]);
        bestErrorDistribution = struct;
    end

catch ME
    disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

end % function

% -------------------------------------------------------------------------
% Local helpers
% -------------------------------------------------------------------------

function opt = setDefaultOptions(optIn)
    opt = struct( ...
        'completeSearch',            false, ...
        'allowXYZvariability',       true, ...
        'measureComputationalTime',  false, ...
        'kFolds',                    10, ...
        'maxTime',                   10, ...
        'maxObjectiveEvaluations',   30, ...
        'acquisitionFunctionName',   'expected-improvement-plus', ...
        'useParallel',               false, ...
        'rngSeed',                   1, ...
        'showPlots',                 false, ...
        'verbose',                   0);
    fn = fieldnames(optIn);
    for k = 1:numel(fn), opt.(fn{k}) = optIn.(fn{k}); end
end

function validateInputs(trainX, trainY, testX, testY)
    assert(ismatrix(trainX) && isnumeric(trainX), 'inputTraining must be a numeric matrix.');
    assert(ismatrix(testX)  && isnumeric(testX),  'inputTest must be a numeric matrix.');
    assert(size(trainX,2) == size(testX,2),       'Feature dimension mismatch between inputTraining and inputTest.');
    assert(size(trainY,2) == 3 && size(testY,2) == 3, 'outputTraining/outputTest must be N-by-3 [x y z].');
    assert(size(trainX,1) == size(trainY,1),      'inputTraining and outputTraining must have the same number of rows.');
    assert(size(testX,1)  == size(testY,1),       'inputTest and outputTest must have the same number of rows.');
end


function [mdl, p] = trainAxis(trainX, trainY, kernel, standardize, isCompleteSearch, hoOpts)
    % Decide which hyperparameters BO is allowed to tune
    if isCompleteSearch
        % Fix (KernelFunction, Standardize) externally; BO tunes the rest
        optHypers = {'BoxConstraint','Epsilon','KernelScale'};
        args = {'KernelFunction', char(kernel), 'Standardize', logical(standardize), ...
                'OptimizeHyperparameters', optHypers, ...
                'HyperparameterOptimizationOptions', hoOpts};
        [mdl] = fitrsvm(trainX, trainY, args{:});
    else
        % Let BO tune everything (including KernelFunction, Standardize)
        args = {'OptimizeHyperparameters', 'auto', ...
                'HyperparameterOptimizationOptions', hoOpts};
        [mdl] = fitrsvm(trainX, trainY, args{:});
    end
    p = getParamsFromModel(mdl);
end

function s = getParamsFromModel(mdl)
    % Robustly extract key hyperparameters from model
    s = struct('KernelFunction','', 'KernelScale',NaN, 'BoxConstraint',NaN, 'Epsilon',NaN, 'Standardize',false);

    % Kernel function name
    if isprop(mdl,'KernelFunction') && ~isempty(mdl.KernelFunction)
        s.KernelFunction = char(mdl.KernelFunction);
    elseif isprop(mdl,'KernelParameters') && isfield(mdl.KernelParameters,'Function')
        s.KernelFunction = char(mdl.KernelParameters.Function);
    end

    % Kernel scale (only meaningful for gaussian/RBF)
    if isprop(mdl,'KernelParameters') && isfield(mdl.KernelParameters,'Scale')
        s.KernelScale = mdl.KernelParameters.Scale;
    end

    % Epsilon (SVR)
    if isprop(mdl,'Epsilon')
        s.Epsilon = mdl.Epsilon;
    end

    % BoxConstraint (C). Some releases store per-observation constraints.
    if isprop(mdl,'BoxConstraints') && ~isempty(mdl.BoxConstraints)
        bc = mdl.BoxConstraints;
        s.BoxConstraint = isscalar(bc) * bc + (~isscalar(bc)) * median(bc);
    elseif isprop(mdl,'ModelParameters') && isfield(mdl.ModelParameters,'BoxConstraint')
        s.BoxConstraint = mdl.ModelParameters.BoxConstraint;
    end

    % Standardization flag
    if isprop(mdl,'IsStandardized')
        s.Standardize = logical(mdl.IsStandardized);
    else
        % Heuristic: if Mu/Sigma exist, model standardized predictors
        hasMu = isprop(mdl,'Mu') && ~isempty(mdl.Mu);
        hasSigma = isprop(mdl,'Sigma') && ~isempty(mdl.Sigma);
        s.Standardize = hasMu || hasSigma;
    end
end

function [mu, sd] = extractErrorSummary(errStruct)
    % Expect errStruct.summary = [meanError, stdError, ...]
    mu = NaN; sd = NaN;
    if isstruct(errStruct)
        if isfield(errStruct, 'summary') && numel(errStruct.summary) >= 2
            mu = errStruct.summary(1);
            sd = errStruct.summary(2);
            return;
        end
        % Fallback names often used
        if isfield(errStruct,'mean'), mu = errStruct.mean; end
        if isfield(errStruct,'std'),  sd = errStruct.std;  end
    end
end

function s = rowParamsToStruct(row, prefix)
    s = struct( ...
        'KernelFunction', row.(prefix+"Kernel"), ...
        'KernelScale',    row.(prefix+"KernelScale"), ...
        'BoxConstraint',  row.(prefix+"BoxConstraint"), ...
        'Epsilon',        row.(prefix+"Epsilon"), ...
        'Standardize',    row.(prefix+"Standardize"));
end

% ====================================================================================================================================================
% D) optimizeSvmFingerprintingPositioning
% ====================================================================================================================================================
function [allResults, bestResult, bestModel, bestParameters, bestErrorDistribution] = optimizeWknnFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, optimizationOptions)
% OPTIMIZEWKNNFINGERPRINTINGPOSITIONING
% Tune Weighted k-NN hyperparameters for RSS fingerprinting positioning
% using exhaustive grid search and k-fold cross-validation over the
% training data only.
%
% New/updated optimizationOptions fields:
%   .kFolds                    Number of cross-validation folds.
%                              Default: 5.
%   .completeSearch            If true, use complete hyperparameter ranges.
%   .measureComputationalTime  If true, computational time is measured only
%                              for the final selected model on the test set.
%
% Important:
%   - allResults contains cross-validation performance over the training set.
%   - bestParameters are selected from cross-validation.
%   - bestResult and bestErrorDistribution are computed once on the test set.
%   - Computational time is not measured during cross-validation.

    try
        
        % ====================================================================
        % Initialization and default options
        % ====================================================================
        %{
            Default options:
            completeSearch = false
            measureComputationalTime = false
            kFolds = 5;
            
        %}
        

        % All default options
        if nargin < 5 || isempty(optimizationOptions)
            optimizationOptions = struct();
        end

        if ~isfield(optimizationOptions, 'completeSearch') || isempty(optimizationOptions.completeSearch)
            optimizationOptions.completeSearch = false;
        end

        if ~isfield(optimizationOptions, 'measureComputationalTime') || isempty(optimizationOptions.measureComputationalTime)
            optimizationOptions.measureComputationalTime = false;
        end

        if isfield(optimizationOptions, 'kFolds') && ~isempty(optimizationOptions.kFolds)
            kFolds = optimizationOptions.kFolds;
        elseif isfield(optimizationOptions, 'kFold') && ~isempty(optimizationOptions.kFold)
            kFolds = optimizationOptions.kFold;
        else
            kFolds = 5;
        end

        validateattributes(kFolds, {'numeric'}, {'scalar', 'integer', '>=', 2}, mfilename, 'optimizationOptions.kFolds');
        nTrainingFingerprints = size(inputTraining, 1);

        % If the requested number of folds is larger than the number of
        % training samples, use leave-one-out style CV.
        kFolds = min(kFolds, nTrainingFingerprints);
        optimizationOptions.kFolds = kFolds;

       
        if size(outputTraining, 1) ~= nTrainingFingerprints
            error('inputTraining and outputTraining must have the same number of rows.');
        end

        if size(inputTest, 1) ~= size(outputTest, 1)
            error('inputTest and outputTest must have the same number of rows.');
        end

        if nTrainingFingerprints < 2
            error('At least two training samples are required for k-fold cross-validation.');
        end

       
        % Create k-fold groups from the training data only
        % Optional reproducibility: if optimizationOptions.randomSeed exists,
        % use it only for creating the folds and then restore the RNG state.
        if isfield(optimizationOptions, 'randomSeed') && ~isempty(optimizationOptions.randomSeed)
            oldRngState = rng;
            cleanupObj = onCleanup(@() rng(oldRngState)); 
            rng(optimizationOptions.randomSeed);
        end
        foldId = createKFoldGroups(nTrainingFingerprints, kFolds);


        % Define hyperparameter grid
        hyperparamters = getWknnHyperparameters();
        if optimizationOptions.completeSearch
            kValues               = hyperparamters.k.completeRange;
            metricIdList          = hyperparamters.metricFunction.completeRange;
            weightFunctionsIdList = hyperparamters.weightFunction.completeRange;
        else
            kValues               = hyperparamters.k.reducedRange;
            metricIdList          = hyperparamters.metricFunction.reducedRange;
            weightFunctionsIdList = hyperparamters.weightFunction.reducedRange;
        end

        % Avoid invalid k values inside CV folds.
        % The smallest training fold occurs when the largest validation fold
        % is removed.
        foldSizes = accumarray(foldId, 1, [kFolds, 1]);
        minFoldTrainingSamples = nTrainingFingerprints - max(foldSizes);

        kValues = kValues(kValues <= minFoldTrainingSamples);

        if isempty(kValues)
            error('No valid k values remain after applying the k-fold split. Reduce kFolds or reduce the k search range.');
        end

        % Create flattened list of all hyperparameter triplets
        [kGrid, metricGrid, weightGrid] = ndgrid(kValues, metricIdList, weightFunctionsIdList);
        kVec      = kGrid(:);
        metricVec = metricGrid(:);
        weightVec = weightGrid(:);
        nComb     = numel(kVec);

        % Table schema
        allResultFields = hyperparamters.allResultsTableField;
        if isstring(allResultFields)
            allResultFields = cellstr(allResultFields);
        end

        nHyperparameterColumns = 3;
        nSummaryColumns        = numel(allResultFields) - nHyperparameterColumns ;

        if nSummaryColumns <= 0
            error('Invalid allResults table schema in hyperparamters.allResultsTableField.');
        end

        resultFields = allResultFields(nHyperparameterColumns + 1:end);

        % Broadcast training data and fold labels to workers
        ITConst   = parallel.pool.Constant(inputTraining);
        OTConst   = parallel.pool.Constant(outputTraining);
        foldConst = parallel.pool.Constant(foldId);
        rows = cell(nComb, 1);

        % ====================================================================
        % MAIN LOOP: cross-validation over training data only
        % ====================================================================
        parfor idx = 1:nComb

            inputTraining_i  = ITConst.Value;
            outputTraining_i = OTConst.Value;
            foldId_i         = foldConst.Value;

            k                 = kVec(idx);
            metricIdx         = metricVec(idx);
            weightFunctionIdx = weightVec(idx);

            foldSummaries = nan(kFolds, nSummaryColumns);

            for foldIdx = 1:kFolds

                validationMask = (foldId_i == foldIdx);
                trainingMask   = ~validationMask;

                inputFoldTraining  = inputTraining_i(trainingMask, :);
                outputFoldTraining = outputTraining_i(trainingMask, :);

                inputValidation    = inputTraining_i(validationMask, :);
                outputValidation   = outputTraining_i(validationMask, :);

                estimations = wknnFingerprintingPositioning( ...
                    inputValidation, ...
                    inputFoldTraining, outputFoldTraining, ...
                    k, metricIdx, weightFunctionIdx);

                err = computePositioningError(estimations, outputValidation);
                currentSummary = err.summary(:).';

                if numel(currentSummary) ~= nSummaryColumns
                    error('computePositioningError(...).summary has %d columns, but the results table expects %d.', ...
                        numel(currentSummary), nSummaryColumns);
                end

                foldSummaries(foldIdx, :) = currentSummary;
            end

            % Average the validation results over the k folds.
            cvSummary = mean(foldSummaries, 1);
            rows{idx} = [double(k), double(metricIdx), double(weightFunctionIdx), cvSummary];
        end

        
        % ====================================================================
        % Get best hyperparamters and final model
        % ====================================================================
        allResultsMat = cell2mat(rows);
        allResults = array2table(allResultsMat, 'VariableNames', allResultFields);

        % Select best hyperparameters from CV results
        meanErrors = allResults.Mean_m;
        validBestCandidates = find(~isnan(meanErrors));

        if isempty(validBestCandidates)
            error('No valid CV result was found. All Mean_m values are NaN.');
        end

        [~, localMinIdx] = min(meanErrors(validBestCandidates));
        minIdx = validBestCandidates(localMinIdx);

        bestParameters = allResults(minIdx, 1:nHyperparameterColumns);

        % Use numeric values directly from the matrix to avoid depending on
        % exact table variable names such as k, metricId, WeightFunc, etc.
        bestK                 = allResultsMat(minIdx, 1);
        bestMetricIdx         = allResultsMat(minIdx, 2);
        bestWeightFunctionIdx = allResultsMat(minIdx, 3);

        % Final model using the full training set
        bestModel = @(inputQuery) wknnFingerprintingPositioning( ...
            inputQuery, ...
            inputTraining, outputTraining, ...
            bestK, bestMetricIdx, bestWeightFunctionIdx);

        % Final evaluation on the test set only
        [testEstimations, computationalTimes] = evaluateFinalWknnModel( ...
            inputTest, ...
            inputTraining, outputTraining, ...
            bestK, bestMetricIdx, bestWeightFunctionIdx, ...
            optimizationOptions.measureComputationalTime);

        bestErrorDistribution = computePositioningError(testEstimations, outputTest);

        testSummary = bestErrorDistribution.summary(:).';

        bestResult = array2table( ...
            [testSummary, mean(computationalTimes), std(computationalTimes)], ...
            'VariableNames', [resultFields,"mean_time","std_time"]);

    catch ERROR
        showErrorMessage(ERROR);
        rethrow(ERROR);
    end
end

% ====================================================================
% Aux functions
% ====================================================================

% Local helper: balanced random k-fold assignment
function foldId = createKFoldGroups(nSamples, kFolds)

    shuffledIndices = randperm(nSamples);
    foldId = zeros(nSamples, 1);

    baseFoldSize = floor(nSamples / kFolds);
    remainder    = mod(nSamples, kFolds);

    startIdx = 1;

    for foldIdx = 1:kFolds
        thisFoldSize = baseFoldSize + double(foldIdx <= remainder);
        stopIdx = startIdx + thisFoldSize - 1;

        foldId(shuffledIndices(startIdx:stopIdx)) = foldIdx;

        startIdx = stopIdx + 1;
    end
end

% Local helper: final test-set inference and optional timing
function [estimations, computationalTimes] = evaluateFinalWknnModel( ...
    inputQuery, inputTraining, outputTraining, ...
    k, metricIdx, weightFunctionIdx, measureComputationalTime)

    nQuery = size(inputQuery, 1);

    if measureComputationalTime

        computationalTimes = zeros(nQuery, 1);
        estimations = zeros(nQuery, size(outputTraining, 2));

        for queryIdx = 1:nQuery

            f = @() wknnFingerprintingPositioning( ...
                inputQuery(queryIdx, :), ...
                inputTraining, outputTraining, ...
                k, metricIdx, weightFunctionIdx);

            computationalTimes(queryIdx) = timeit(f) * 1000;  % ms/query
            estimations(queryIdx, :) = f();
        end

    else

        estimations = wknnFingerprintingPositioning( ...
            inputQuery, ...
            inputTraining, outputTraining, ...
            k, metricIdx, weightFunctionIdx);

        computationalTimes = nan(nQuery, 1);
    end
end

% Get WKNN Hyperparameters
function  hyperparamters = getWknnHyperparameters()
    
    % Wk-NN Algorithm
    %-----------------------------------------------------------------------------------------------------------------
    hyperparamters.hyperparameterList                  = ["metricFunction","weightFunction","k"];
    hyperparamters.hyperparameterList_optimizationType = [1,1,3];
    hyperparamters.allResultsTableField                = {'k','metricId','WeightFunc','Pct50_m','Pct90_m','Pct99_m','Mean_m','Std_m'};
    % Full search
    hyperparamters.k.completeRange              = [1:1:20 25:5:40];
    hyperparamters.weightFunction.completeRange = 1:1:3;
    hyperparamters.metricFunction.completeRange = [1 2 5 7 9 16 18 21];
    % Reduced search space
    hyperparamters.k.reducedRange              = 1:1:15;
    hyperparamters.weightFunction.reducedRange = 3;
    hyperparamters.metricFunction.reducedRange = 1:2;
    %-----------------------------------------------------------------------------------------------------------------

end


% ====================================================================================================================================================
% E) Plots and tables
% ====================================================================================================================================================
function plotUtils = getPlotUtils()
% GETPLOTUTILS Provides structure to standarize plots.
%
%   pltUtils = getPlotUitls() Createa a MATLAB structure with some
%   definitions to standarized plots.
%   
%   This function creates a structure with different elements that can be
%   used to generate a plot. The elements that are created here are:
%   - Set of colors
%   - Set of markers
%   - Text font size: labelSize, ticsSize, legendSize
%  
%   Output:
%   -------
%   - plotUtils: Structure the above-mentioned data
%   

%% Output structure and basic elements
plotUtils = struct;

% =================================
% Single figure default options
% =================================
plotUtils.labelSize  = 28;   
plotUtils.titleSize  = 38;
plotUtils.ticsSize   = 18;
plotUtils.legendSize = 28;

plotUtils.textSize       = 35;
plotUtils.textTitleSize  = 40;
plotUtils.textSizeLabels = 30;
plotUtils.legendTextSize  = 30;

plotUtils.bigFigure.labelSize  = 35;   
plotUtils.bigFigure.titleSize  = 43;
plotUtils.bigFigure.ticsSize   = 30;
plotUtils.bigFigure.legendSize = 35;


% =================================
% Subplot with 2 figures
% =================================
plotUtils.subplot2.labelSize  = 28;   
plotUtils.subplot2.titleSize  = 35;
plotUtils.subplot2.ticsSize   = 18;
plotUtils.subplot2.legendSize = 28;

% =================================
% Subplot with 4 figures
% =================================
plotUtils.subplot4.labelSize  = 18;   
plotUtils.subplot4.titleSize  = 22;
plotUtils.subplot4.ticsSize   = 12;
plotUtils.subplot4.legendSize = 17;

pltSize = 0.35;
plotUtils.subplot4.position = zeros(4,4);
plotUtils.subplot4.position(1,:) = [0.1 0.55 pltSize pltSize];
plotUtils.subplot4.position(2,:) = [0.55 0.55 pltSize pltSize];
plotUtils.subplot4.position(3,:) = [0.1 0.1 pltSize pltSize];
plotUtils.subplot4.position(4,:) = [0.55 0.1 pltSize pltSize];

% =================================
% Subplot with 4x4 figures
% =================================
plotUtils.subplot4x4.labelSize  = 13;   
plotUtils.subplot4x4.titleSize  = 18;
plotUtils.subplot4x4.ticsSize   = 7;
plotUtils.subplot4x4.legendSize = 12;

pltSize = 0.35;
plotUtils.subplot4.position = zeros(4,4);
plotUtils.subplot4.position(1,:) = [0.1 0.55 pltSize pltSize];
plotUtils.subplot4.position(2,:) = [0.55 0.55 pltSize pltSize];
plotUtils.subplot4.position(3,:) = [0.1 0.1 pltSize pltSize];
plotUtils.subplot4.position(4,:) = [0.55 0.1 pltSize pltSize];

%% Markers
% See
% https://www.mathworks.com/help/matlab/creating_plots/specify-plot-colors.html
% for more
plotUtils.markers = ['o' '+' '*' '.' 'x' '_' '|' 's' 'd' '^' 'v' '>' '<'  'p' 'h'];
plotUtils.lineStyles = [":","-","--"];
%plotUtils.markers = ["o" "+" "*" "." "x" "_" "|" "square" "diamond" "^" ">" "<" "pentagram" "hexagram" "none"];

%% Colors
%pUtils.colors = ["y" "m" "c" "r" "g" "b" "w" "k"];
plotUtils.colors = [0 0 0; ... % Black
                    0 0 1; ... % Blue
                    0 1 0; ... % Green
                    1 0 0; ... % Red
                    1 0 1; ...
                    1 1 0; ...
                    0 0.4470 0.7410; ...
                    0.8500 0.3250 0.0980; ...
                    0.9290 0.6940 0.1250; ...
                    0.4940 0.1840 0.5560; ...
                    0.4660 0.6740 0.1880; ...
                    0.3010 0.7450 0.9330; ...
                    0.6350 0.0780 0.1840]; ...

plotUtils.basicPalette = [  % HEX        Color
    1 0 0;...               %"#FF0000"   red
    0 1 0;...               %"#00FF00"   green
    0 0 1;...               %"#0000FF"   blue
    0 1 1;...               %"#00FFFF"   cyan
    1 0 1;...               %"#FF00FF"   magenta
    1 1 0;...               %"#FFFF00"   yellow
    0 0 0;...               %"#000000"   black
    1 1 1];                 %"#FFFFFF"   white

plotUtils.advancePalette = [    % RGB (0..1); hex for reference
    0.0000 0.4470 0.7410;... % #0072BD  (MATLAB blue)
    0.8500 0.3250 0.0980;... % #D95319  (MATLAB orange)
    0.9290 0.6940 0.1250;... % #EDB120  (MATLAB yellow)
    0.4940 0.1840 0.5560;... % #7E2F8E  (MATLAB purple)
    0.4660 0.6740 0.1880;... % #77AC30  (MATLAB green)
    0.3010 0.7450 0.9330;... % #4DBEEE  (MATLAB light blue)
    0.6350 0.0780 0.1840;... % #A2142F  (MATLAB dark red)
    % --- Okabe–Ito (color-blind safe) ---
    0.9020 0.6235 0.0000;... % #E69F00
    0.3373 0.7059 0.9137;... % #56B4E9
    0.0000 0.6196 0.4510;... % #009E73
    0.9412 0.8941 0.2588;... % #F0E442
    0.0000 0.4471 0.6980;... % #0072B2
    0.8353 0.3686 0.0000;... % #D55E00
    0.8000 0.4745 0.6549;... % #CC79A7
    0.0000 0.0000 0.0000;... % #000000 (black)
    % --- ColorBrewer Dark2 ---
    0.1059 0.6196 0.4667;... % #1B9E77
    0.8510 0.3725 0.0078;... % #D95F02
    0.4588 0.4392 0.7020;... % #7570B3
    0.9059 0.1608 0.5412;... % #E7298A
    0.4000 0.6510 0.1176;... % #66A61E
    0.9020 0.6706 0.0078;... % #E6AB02
    0.6510 0.4627 0.1137;... % #A6761D
    0.4000 0.4000 0.4000;... % #666666 (gray)
    % --- Matplotlib/tab10 ---
    0.1216 0.4667 0.7059;... % #1F77B4
    1.0000 0.4980 0.0549;... % #FF7F0E
    0.1725 0.6275 0.1725;... % #2CA02C
    0.8392 0.1529 0.1569;... % #D62728
    0.5804 0.4039 0.7412;... % #9467BD
    0.5490 0.3373 0.2941;... % #8C564B
    0.8902 0.4667 0.7608;... % #E377C2
    0.4980 0.4980 0.4980;... % #7F7F7F
    0.7373 0.7412 0.1333;... % #BCBD22
    0.0902 0.7451 0.8118;... % #17BECF
];

plotUtils.colorLOS = 'b';
plotUtils.colorNLOS = 'r';

% paper sizes
plotUtils.a4PaperSizeHorizontal = [0 0 29.7 21];
plotUtils.a4PaperSizeVertical   = [0 0 21 29.7];

% Print format
plotUtils.numberFormat  = '%.2f';
plotUtils.numberFormat2 = '%.4f';

% Color for plot
darkGray        = [0.20 0.20 0.20];  % gris oscuro
midGray         = [0.50 0.50 0.50];  % gris medio
lightGray       = [0.80 0.80 0.80];  % gris claro
plotUtils.grays = [darkGray; midGray; lightGray];


end


function matlabTableToLatexTable(dt)
% matlabTableToLatexTable 
%   matlabTableToLatexTable(dt.columnNames, dt.rowNames, dt.dataMatrix) takes a matlab table
%   and convert its into a string table for latex.   
%
%   Inputs:
%   dt.columnNames - Name of the columns
%   dt.rowNames       -> Name of the tables
%   dt.dataMatrix     -> dt.dataMatrix to show in the table. Can include the standard
%   deviation dt.dataMatrix to be shown close the corresponding dt.dataMatrix.
%   dt.outputPath -> Path of the output txt file.
%   dt.stdMode     -> True if the table contains the standard deviation and false if
%   not.
%   dt.tableCaption -> Caption text to be add to the table.
%   dt.tableLabel   -> Table label for the latex project.
%   dt.tableCaption -> 1 for table* 0 for normal table
%
%   Output:
%   Txt file with the table prepare to be copied and pasted into a latex
%   project.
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
try

    % Latex commands 
    greyRow = "\rowcolor{lGray}";
    
    fontSizeValues = ["\tiny" ...
                        "\scriptsize" ...
                        "\footnotesize" ...
                        "\small" ...
                        "\normalsize" ...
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
    
     Table format
        1 -> table*
        2 -> table
    %}
    
        %% Initial checks and default values
        if (~isfield(dt,"tableType"))
            dt.tableType = 1;
        end
        
        % If stdMatrix is empty it is assumed that no stdMatrix functions are neccesary.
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
            fprintf(latexFile,'%s \n',strcat("\begin{table*}[h!]"));
        elseif (dt.tableType == 1)
            fprintf(latexFile,'%s \n',strcat("\begin{table}[h!]"));
        end
        
        % Caption size
        fprintf(latexFile,'%s \n',strcat("\captionsetup{font=",erase(fontSizeValues(dt.fontSize),'\'),"}"));  
        fprintf(latexFile,'%s \n',strcat("\caption{",dt.tableCaption,"}"));       
        fprintf(latexFile,'%s \n',strcat("\centering"));
        
        % Font size
        fprintf(latexFile,'%s \n',strcat(fontSizeValues(dt.fontSize)));
        
        % Table init

        if (isfield(dt,'columnSeparation'))
            fprintf(latexFile,'%s \n',strcat("\setlength{\tabcolsep}{",num2str(dt.columnSeparation),"pt} ")); 
        end
        text = strcat("\begin{tabular}{",getColumnsConfiguration(dt),"}");
        fprintf(latexFile,'%s \n',text);
        fprintf(latexFile,'%s \n',strcat("\toprule"));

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
                if((j > 0) && (j < nColumns)) % Intermidiate column 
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
                text = strcat(text," \bottomrule ");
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
    %{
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
%}

end

function text = writeLabel(labels,i,j,type)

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
    contans a 1xn matrix indicating the positiong of the desired vertical
    separators considering the the vertical separator is just to the right of
    the value indicated by the index. Both must be considered from 1 to the
    maximum value, but their origin is different, for the row it only
    considereds the row meanwhile in the case of teh data matrix it starts with
    the first data column. 

    The ooutput of the function must be something like:
    Example 1 (Default): 'ccc|cccccccc' (For the case of three row name columns and 8 dataMatrix).
    Example 2 (Same as before but with rowNameVerticalSeparatorPosition = [2]  and dataVerticalSeparatorPosition = [2 4 6]) 'cc|c|cc|cc|cc|cc' (For the case of three row name columns and 8 dataMatrix).

    21/0//2025
    Fernando J. Aranda
%}
    
    % Feault format (vertical line to separate row names from data)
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

    try
        if (dt.stdMode == 1  && sum(dt.stdMatrix(:,j),'omitnan')>0)
            valueText = strcat("$",num2str(dt.dataMatrix(i,j),dt.valuesFormat(j))," $ ($",num2str(dt.stdMatrix(i,j),dt.stdFormat(j)) ," $)");
        else
            valueText = strcat("$",num2str(dt.dataMatrix(i,j),dt.valuesFormat(j))," $ ");
        end
    
        if (dt.valuesColor(i,j) ~= 0)
            valueText = strcat(" \textcolor{",dt.colorsCode(dt.valuesColor(i,j) ),"}{",valueText,"}");
        end
    
        if (isnan(dt.dataMatrix(i,j)))
            valueText = strcat("--");
        end
    
        text = strcat(text," ",valueText);
    
    catch ERROR
        showErrorMessage(ERROR)
    end
end

function idx = check_adjacent_duplicates(S)
    % Check horizontally (rows): adjacent strings in the same row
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

function [positionInGroup, groupIndex, groupSize] = detectConsecutiveStringGroups(v)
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


% ====================================================================================================================================================
% C) Heatmaps
% ====================================================================================================================================================
function heatmaps = plotRSSHeatmapsGrid(~,RSS, coords, gridStep, interpMethod,label)
% plotRSSHeatmapsGrid
%
% Creates one RSS heatmap per transmitter.
%
% Inputs:
%   RSS          : N x T matrix
%                  N = number of fingerprinting points
%                  T = number of transmitters
%
%   coords       : N x 2 matrix with coordinates [x, y]
%
%   gridStep     : grid cell size, for example 0.5, 1, 2, etc.
%
%   interpMethod : optional interpolation method:
%                  'natural', 'linear', or 'nearest'
%                  Default: 'natural'
%
% Output:
%   heatmaps     : structure containing the generated grids

    if nargin < 4
        interpMethod = 'natural';
    end

    % -------------------------------
    % Input validation
    % -------------------------------
    if size(RSS, 1) ~= size(coords, 1)
        error('RSS and coords must have the same number of rows.');
    end

    if size(coords, 2) ~= 2
        error('coords must be an N x 2 matrix: [x, y].');
    end

    if ~isscalar(gridStep) || gridStep <= 0
        error('gridStep must be a positive scalar.');
    end

    x = coords(:, 1);
    y = coords(:, 2);

    numTx = size(RSS, 2);

    % -------------------------------
    % Define grid edges and centers
    % -------------------------------
    xMin = floor(min(x) / gridStep) * gridStep;
    xMax = ceil(max(x) / gridStep) * gridStep;

    yMin = floor(min(y) / gridStep) * gridStep;
    yMax = ceil(max(y) / gridStep) * gridStep;

    if xMin == xMax
        xMax = xMin + gridStep;
    end

    if yMin == yMax
        yMax = yMin + gridStep;
    end

    xEdges = xMin:gridStep:xMax;
    yEdges = yMin:gridStep:yMax;

    xCenters = xEdges(1:end-1) + gridStep / 2;
    yCenters = yEdges(1:end-1) + gridStep / 2;

    [Xgrid, Ygrid] = meshgrid(xCenters, yCenters);

    nx = numel(xCenters);
    ny = numel(yCenters);

    % Store output
    heatmaps.X = Xgrid;
    heatmaps.Y = Ygrid;
    heatmaps.Z = cell(numTx, 1);
    heatmaps.xCenters = xCenters;
    heatmaps.yCenters = yCenters;

    % -------------------------------
    % Assign real points to grid cells
    % -------------------------------
    xBinAll = discretize(x, xEdges);
    yBinAll = discretize(y, yEdges);

    channelLabels = ["Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39","Ch 37","Ch 38","Ch 39"];
    group = [1 1 1 2 2 2 3 3 3 4 4 4];

    for tx = 1:numTx

        rssTx = RSS(:, tx);

        valid = ~isnan(x) & ~isnan(y) & ~isnan(rssTx) & ...
                ~isnan(xBinAll) & ~isnan(yBinAll);

        xBin = xBinAll(valid);
        yBin = yBinAll(valid);
        rssValid = rssTx(valid);

        % Grid initialized with NaN
        Zmeasured = NaN(ny, nx);

        % Convert 2D grid indices to linear indices
        linearIdx = sub2ind([ny, nx], yBin, xBin);

        % If multiple measured points fall in the same grid cell,
        % use their average RSS value.
        cellValues = accumarray( ...
            linearIdx, ...
            rssValid, ...
            [ny * nx, 1], ...
            @mean, ...
            NaN);

        Zmeasured(:) = cellValues;

        % -------------------------------
        % Interpolate missing grid cells
        % -------------------------------
        Zfinal = Zmeasured;

        measuredMask = ~isnan(Zmeasured);
        missingMask = isnan(Zmeasured);

        if nnz(measuredMask) == 0
            warning('Transmitter %d has no valid RSS values. Skipping.', tx);
            continue;
        elseif nnz(measuredMask) == 1
            % If only one valid point exists, fill everything with that value
            Zfinal(missingMask) = Zmeasured(measuredMask);
        else
            % Interpolate only the empty cells
            try
                F = scatteredInterpolant( ...
                    Xgrid(measuredMask), ...
                    Ygrid(measuredMask), ...
                    Zmeasured(measuredMask), ...
                    interpMethod, ...
                    'nearest');

                Zinterp = F(Xgrid, Ygrid);

                % Keep real measured grid-cell values unchanged
                Zfinal(missingMask) = Zinterp(missingMask);

            catch
                % Fallback to nearest-neighbor filling
                warning('Interpolation failed for transmitter %d. Using nearest neighbor.', tx);

                Zfinal = nearestFill(Xgrid, Ygrid, Zmeasured);
            end
        end

        heatmaps.Z{tx} = Zfinal;

        %-------------------------------
        % Plot heatmap - larger map, smaller text, no dots
        % -------------------------------
        
        % Smaller fonts
        tickSize  = 8;
        labelSize = 10;
        titleSize = 10;
        
        rssLimits = [-70 -30];
        
        % Slightly wider than high
        figWidth  = 10.0;   % cm
        figHeight = 7.0;    % cm
        
        fig = figure( ...
            'Units','centimeters', ...
            'Position',[2 2 figWidth figHeight], ...
            'PaperUnits','centimeters', ...
            'PaperSize',[figWidth figHeight], ...
            'PaperPosition',[0 0 figWidth figHeight], ...
            'Color','w', ...
            'Visible','off');
        
        ax = axes(fig);
        
        imagesc(ax, xCenters, yCenters, Zfinal);
        set(ax, 'YDir', 'normal');
        
        % Do not use axis equal if you want a wider figure
        axis(ax, 'tight');
        
        % Make the heatmap box slightly wider than high
        pbaspect(ax, [1.25 1 1]);
        
        colormap(ax, turbo);
        clim(ax, rssLimits);     % Use caxis(ax,rssLimits) for older MATLAB versions
        
        % Axes formatting
        set(ax, 'FontName', 'Times New Roman', 'FontSize', tickSize, 'LineWidth', 0.5,'Box', 'on');
        xlabel(ax, 'x (m)',  'FontSize', labelSize,  'FontName', 'Times New Roman',  'Interpreter', 'none');
        ylabel(ax, 'y (m)', 'FontSize', labelSize, 'FontName', 'Times New Roman', 'Interpreter', 'none');
        
        if (contains(label,"FSLWA"))

            txValue = string(group(tx));
            if (group(tx)<3)
                labelChar = char(strcat(label,"1"));
            else
                labelChar = char(strcat(label,"2"));
            end
            titleText = sprintf('Port %s - %s - %s', txValue, labelChar, channelLabels(tx(1)));

        else
            labelChar = char(string(label));
            txValue = string(group(tx));
            titleText = sprintf('%s %s - %s', labelChar, txValue, channelLabels(tx(1))); 
        end
        
        title(ax, titleText, 'FontSize', titleSize, 'FontName', 'Times New Roman', 'Interpreter', 'none');
        
        % Colorbar formatting
        cb                   = colorbar(ax);
        cb.FontName          = 'Times New Roman';
        cb.FontSize          = tickSize;
        cb.Label.String      = 'RSS (dBm)';
        cb.Label.FontName    = 'Times New Roman';
        cb.Label.FontSize    = labelSize;
        cb.Label.Interpreter = 'none';
        
        % Make the heatmap occupy more space inside the PDF
        ax.Position = [0.10 0.14 0.73 0.75];
        cb.Position = [0.86 0.14 0.030 0.75];
        
        % Re-apply common color limits
        clim(ax, rssLimits);
        
        % Output folder
        outputFolder = fullfile('results', 'Heatmaps');
        if ~exist(outputFolder, 'dir')
            mkdir(outputFolder);
        end
        
        titleText = strrep(titleText," ","_");
        titleText = strrep(titleText,"-","_");
        outputFile = fullfile( ...
            outputFolder, ...
            sprintf('%s.pdf', titleText));
        
        exportgraphics(fig, outputFile, ...
            'ContentType', 'vector', ...
            'BackgroundColor', 'white');
         % savefig(fig,fullfile(outputFolder, 'measurementTime.fig'));
        
        close(fig);
            end
end

function Zfilled = nearestFill(Xgrid, Ygrid, Z)
% Fills NaN values using nearest measured grid value.

    Zfilled = Z;

    measuredMask = ~isnan(Z);
    missingMask = isnan(Z);

    measuredX = Xgrid(measuredMask);
    measuredY = Ygrid(measuredMask);
    measuredZ = Z(measuredMask);

    missingX = Xgrid(missingMask);
    missingY = Ygrid(missingMask);

    filledValues = NaN(size(missingX));

    for k = 1:numel(missingX)
        distances = (measuredX - missingX(k)).^2 + ...
                    (measuredY - missingY(k)).^2;

        [~, idx] = min(distances);
        filledValues(k) = measuredZ(idx);
    end

    Zfilled(missingMask) = filledValues;
end

% ====================================================================================================================================================
% D ) Utils, Plots and Tables
% ====================================================================================================================================================
function pAdjusted = holmAdjust(p)

    p = p(:);
    m = numel(p);

    [pSorted, order] = sort(p);

    adjustedSorted = (m:-1:1)' .* pSorted;
    adjustedSorted = cummax(adjustedSorted);
    adjustedSorted = min(adjustedSorted, 1);

    pAdjusted = nan(m,1);
    pAdjusted(order) = adjustedSorted;
end

