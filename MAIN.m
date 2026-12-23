% ==================================================================================================
%  BLE Positioning Solutions via Separate-Channel Fingerprinting and Frequency Scanned Antennas
% ==================================================================================================
% Supporting code for results reproducibility.
% journal: Results in Engineering (Elsevier)
% Authors: Fernando J. Aranda, Antonio Hernández Mateos, José A. López Pastor, José Luis Gómez
% Tornero, and Fernando J. Álvarez
% Corresponding author: Fernando J. Aranda (fer@unex.es)
% Notes: See README.md for project organization and required dependencies.
% Last check: 10/12/2026
%
% Structure
% 0) Workspace preparation
% 1) Transform raw data to COLF format and create fingerprinting matrices
% 2) Positioning models training and testing with all data
%   2.1) Training the models
%   2.2) Results table and CDF plots
%   2.3) Computational time
% 3) Statistical Analysis
%   3.1) Create table and linear mixed-effects model
%   3.2) ANOVA analysis
%   3.3) Planned contrast analysis
%   3.4) Robustness of the analysis
% 4) Database degradation and effect of obstacles
%   4.1) Estimations and error for each test set independently.
%   4.2) Performance degradation with time (no furniture)
%   4.3) Performance degradation with changes in environment (furniture)
% 5) Measurement time effect
% 6) RSS representation (Heatmaps)
% 7) Single-channel fingerprinting with Wk-NN (Table A2)
% Annex
% Local functions used only by this script
%

%% 0) Workspace preparation
% ==================================================================================================
% In order to work with the database "Bluetooth Low Energy Separate Channel Fingerprinting dataset",
% with Frequency-Scanned Antennas and Monopole, it must be downloaded from:
%
% <https://zenodo.org/records/14548531>
%
% The content of the .zip folder must be placed in a folder called "rawData", at the same level
% as this script. This version is processed by the function "parseRawDataToColfDbFormat" which
% transforms it into a MATLAB structure. All other folders will be automatically generated.
%
% Reusable functions are distributed in the project functions folder.
% Four original dependencies are still required; see README.md before running.
clc
clearvars
close all
warning('off')

% External functions needed for this script
projectRoot = pwd;
addpath(fullfile(projectRoot,'matlab'));

% Print the title banner
fprintf("BLE Positioning Solutions via Separate-Channel Fingerprinting and Frequency Scanned Antennas");


% === Update options ===
updateOptions = struct();
updateOptions.regenerateMatlabData = false;                     % true: replace matlabData/matlabData.mat.
updateOptions.baseSeed = 1;                                     % Seed for reproducibility
updateOptions.measureHyperparameterSelectionTime = false;       % Optional; repeats the complete search with timeit.
updateOptions.measureFinalTrainingTime = true;                  % Measure the final model training time?
updateOptions.measureTestTime = true;
updateOptions.matlabVersion    = ver('matlab').Release;         % Matlab version
updateOptions.noFurnitureCampaignIds = [1 8 15 22 29 51 86 94];
updateOptions.furnitureCampaignIds   = [150 220 290 510 940];   % Encoded physical day multiplied by ten.
updateOptions.logErrorOffset = 0.01;                            % Metres, as in the existing statistical analysis.
updateOptions.runSingleChannelStudy = true;
updateOptions.singleChannelSeed = 1;
updateOptions.figureVisibility = "off";
updateOptions.markerSize = 6;                             % Marker size of every plot with markers (points).
updateOptions.exportComputationalTimeFigures = false;     % true: export computational-time CDFs.

% === Check ===
if strlength(updateOptions.matlabVersion) == 0
    updateOptions.matlabVersion = string(computer) + "; MATLAB " + string(version);
end

% === Create output folder ===
resultsFolder = fullfile(projectRoot,'results');
if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

% === Create matlabData folder ===
% Folder with matlab data structures used by this script
matlabDataFolder = fullfile(projectRoot,'matlabData');
if ~isfolder(matlabDataFolder)
    mkdir(matlabDataFolder);
end

% === CONSTANTS ===
matlabData.TYPE_LABELS = ["Monopoles-UC","Monopoles-SC","FSLWA-UC","FSLWA-SC"];
matlabData.ALGORITHM_LABELS     = ["SVR","Wk-NN","MLP","GRP"];
TRAINING_ID        = 1;
TEST_ID            = 3;
SVM_ID             = 1;
SVM_LABEL          = "SVR";
WkNN_ID            = 2;
WkNN_LABEL         = "Wk-NN";
NNet_ID            = 3;
NNet_LABEL         = "NNet";
GRP_ID             = 4;
GRP_LABEL          = "GRP";
MONOPOLES_UC_ID    = 1;
MONOPOLES_UC_LABEL = "Monopoles-UC";
MONOPOLES_SC_ID    = 2;
MONOPOLES_SC_LABEL = "Monopoles-SC";
FSLWA_UC_ID        = 3;
FSLWA_UC_LABEL     = "FSLWA-UC";
FSLWA_SC_ID        = 4;
FSLWA_SC_LABEL     = "FSLWA-SC";
ALGORITHMS_IDS     = [SVM_ID, WkNN_ID, NNet_ID, GRP_ID];
TYPE_IDS           = [MONOPOLES_UC_ID, MONOPOLES_SC_ID, FSLWA_UC_ID, FSLWA_SC_ID];
ALGORITHMS_LABELS  = [SVM_LABEL, WkNN_LABEL, NNet_LABEL, GRP_LABEL];
TYPE_LABELS        = [MONOPOLES_UC_LABEL, MONOPOLES_SC_LABEL, FSLWA_UC_LABEL, FSLWA_SC_LABEL];

% === FIGURE STYLE (shared by every figure) ===
% Every figure is created with createStyledFigure, formatted with applyFigureStyle and saved with
% exportStyledFigure. The default size, fonts and line widths are defined in matlab/getFigureStyle.m,
% which is also used by plotRSSHeatmapsGrid, so all figures (including the heatmaps) share one style.
% The general options figureVisibility and markerSize of updateOptions are applied here.
figureStyle = getFigureStyle(struct( ...
    'visibility', updateOptions.figureVisibility, ...
    'markerSize', updateOptions.markerSize));

%% 1 Transform data to COLF format and create fingerprinting matrices
% ==================================================================================================
% In order to enhance data usability, here a Canonical Observation-Level Format (COLF) is used to
% adapt the raw data. From this format, the fingerprinting datasets used are computed. The original
% dataset contains a calibration set and several testing sets collected on different days,
% with and without furniture. From each set two matrices are created, one with RSS arranged as a
% fingerprints and the associated coordinates matrix.
%
% - Data from the monopoles and the FSLWA are treated as different systems.
% - For each two sets are created: one taking into account channel separation (CS), where each
%   transmitter and frequency has a particular place in the matrix, and Unified Channel (UC),
%   where RSS from all channels is averaged.

% === From raw data to COLF ===
fprintf("  ");
fprintf("1) Transform data to COLF format and create fingerprinting matrices");
[monopolesDb, flwaDb] = parseRawDataToColfDbFormat();

% === From COLF to fingerprinting matrices ===
disp(" Adapt databases to fingerprinting format.")
% Unified channel (UC)
fslwaUc     = colfToFingerprintingMatrices(flwaDb);
monopolesUc = colfToFingerprintingMatrices(monopolesDb);
% Channel Separation (CS)
flags.separateFrequencies = true;
fslwaSc     = colfToFingerprintingMatrices(flwaDb,flags);
monopolesSc = colfToFingerprintingMatrices(monopolesDb,flags);

% Utils for plots (used later)
pltUtils = getPlotUtils();

%% 2 Positioning models training and testing with all data
% ==================================================================================================
% In this work the following fingerprinting algorithms are used: Weighted-k Nearest Neighbours
% (Wk-NN), Support Vector Machines (SVM), Neural Networks (NNet) and Gaussian Process Regression
% (GRP). For each algorithm a positioning model is created using cross-validation (kFold = 5) over
% the training data to select the best hyperparameters.
%
% For each algorithm, a model is created for (i) monopoles with UC (baseline), (ii) monopoles with
% CS, (iii) FSLWA with UC and (iv) FSLWA with CS. Once the model is trained, it is tested using all
% test data for each configuration available in the dataset (all days, with and without furniture).
% The functions "optimize..." are in charge of training the model and evaluating it.
fprintf("  ");
fprintf("2) Positioning models training and testing with all data");

% 2.1 Check previously trained data ----------------------------------------------------------------
% Structure with all datasets and channel strategy combinations
dataBases = {monopolesUc, monopolesSc, fslwaUc, fslwaSc};
dataSets = cell(1,4);
for typeId = TYPE_IDS
    db = dataBases{typeId};
    dataSets{typeId}.inputTraining  = db.target(1).dbType(TRAINING_ID).featureMatrix;
    dataSets{typeId}.outputTraining = db.target(1).dbType(TRAINING_ID).referenceMatrix(:,1:3);
    dataSets{typeId}.inputTest      = db.target(1).dbType(TEST_ID).featureMatrix;
    dataSets{typeId}.referenceTest  = db.target(1).dbType(TEST_ID).referenceMatrix;
    dataSets{typeId}.outputTest     = dataSets{typeId}.referenceTest(:,1:3);
    expectedFeatures = 4;

    % Check: Correct number of features for UC (4) and SC (4*3=12).
    if ismember(typeId,[2 4]), expectedFeatures = 12; end
    assert(size(dataSets{typeId}.inputTraining,2) == expectedFeatures && ...
           size(dataSets{typeId}.inputTest,2) == expectedFeatures, ...
           'Configuration %d must have M = %d columns.', typeId, expectedFeatures);
end

% Fingerprinting training options (check documentation)
optimizationFlags = struct();
optimizationFlags.measureComputationalTime = updateOptions.measureTestTime;
optimizationFlags.completeSearch           = false; % TODO: Change to have only one option for completeSearch or reducedSearch
optimizationFlags.reducedSearch            = true;  % Not read by the optimizers: only completeSearch selects the search space.
optimizationFlags.allowXYZvariability      = false;
optimizationFlags.maxTime                  = 10;
optimizationFlags.trainingTime             = optimizationFlags.maxTime;
optimizationFlags.kFolds                   = 5; % TODO: Change to unify
optimizationFlags.kfold                    = optimizationFlags.kFolds;
optimizationFlags.verbose                  = 0;
optimizationFlags.acquisitionFunctionName  = 'expected-improvement-plus';
optimizationFlags.measureHyperparameterSelectionTime = updateOptions.measureHyperparameterSelectionTime;
optimizationFlags.measureFinalTrainingTime = updateOptions.measureFinalTrainingTime;
optimizationFlags.measureTestTime          = updateOptions.measureTestTime;
optimizationFlags.rngSeed                  = updateOptions.baseSeed; % TODO: Change to unify!
optimizationFlags.randomSeed               = updateOptions.baseSeed;

% === Check pretrained data (to save time) ===

% Location of aux data
cacheFile = fullfile(matlabDataFolder,'matlabData.mat');
cacheConfig = struct('schemaVersion',1, ...                           % Version
                      'optimizationOptions',optimizationFlags, ...    % Fingerprinting model optimization options
                      'platform',updateOptions.matlabVersion);        % MatlabVersion
useSavedData = false;

if isfile(cacheFile) && ~updateOptions.regenerateMatlabData
    savedWorkspace = load(cacheFile,'matlabData');

    % Check if loaded data agrees with selected configuration
    if isfield(savedWorkspace,'matlabData')
        candidateData = savedWorkspace.matlabData;

        % Fields that determine the training process
        requiredFields = {'cacheConfig','dataSets','models','errorStruct', ...
            'optimizationOptions','runSeeds'};

        % Check if available data has the same fields
        useSavedData = all(isfield(candidateData,requiredFields)) && ...
            isequaln(candidateData.cacheConfig,cacheConfig) && isequaln(candidateData.dataSets,dataSets);

        if useSavedData
            matlabData = candidateData;
            fprintf(' Loading previously generated models from: %s.\n',cacheFile);
        end
    end
    if ~useSavedData
        fprintf('Saved models do not match the current data/options; regenerating them.\n');
    end
    clear savedWorkspace candidateData
end

% === Train models ===
% If there are no previously generated models, they are trained here:
if ~useSavedData
    matlabData = struct();
    matlabData.cacheConfig = cacheConfig;
    matlabData.dataSets = dataSets;
    matlabData.optimizationOptions = optimizationFlags;
    matlabData.models = struct();
    matlabData.errorStruct = struct();
    matlabData.runSeeds = updateOptions.baseSeed;
    matlabData.TYPE_LABELS = TYPE_LABELS;
    matlabData.ALGORITHM_LABELS     = ALGORITHMS_LABELS;

     flags = optimizationFlags;
     flags.rngSeed = matlabData.runSeeds(1); % TODO Change
     flags.randomSeed = flags.rngSeed;
     for typeId = TYPE_IDS
         inputs = dataSets{typeId};
         for algorithmIdx = ALGORITHMS_IDS
             rng(flags.rngSeed,'twister');
             fprintf(' -> configuration %d/4, algorithm %d/4.\n', typeId,algorithmIdx);

             % Only campaigns without furniture
             bool = boolean(inputs.referenceTest(:,4)<100);

              switch algorithmIdx
                 case SVM_ID
                     [~, bestResult,model,params,errorStr,timing] = ...
                         optimizeSvmFingerprintingPositioning(inputs.inputTraining,inputs.inputTest(bool,:), ...
                         inputs.outputTraining,inputs.outputTest(bool,:),flags);
                 case WkNN_ID
                     [~,bestResult,model,params,errorStr,timing] = ...
                         optimizeWknnFingerprintingPositioning(inputs.inputTraining,inputs.inputTest(bool,:), ...
                         inputs.outputTraining,inputs.outputTest(bool,:),flags);
                 case NNet_ID
                     [~,bestResult,model,params,errorStr,timing] = ...
                         optimizeNeuralNetworkFingerprintingPositioning(inputs.inputTraining,inputs.inputTest(bool,:), ...
                         inputs.outputTraining,inputs.outputTest(bool,:),flags);
                 case GRP_ID
                     [~,bestResult,model,params,errorStr,timing] = ...
                         optimizeGaussianProcessFingerprintingPositioning(inputs.inputTraining,inputs.inputTest(bool,:), ...
                         inputs.outputTraining,inputs.outputTest(bool,:),flags);
                 otherwise
                     error('Unknown algorithm index: %d.',algorithmIdx);
              end

              % Results structure
              matlabData.models.type(typeId).algorithm(algorithmIdx).model         = model;
              matlabData.models.type(typeId).algorithm(algorithmIdx).param         = params;
              matlabData.models.type(typeId).algorithm(algorithmIdx).timing        = timing;
              matlabData.models.type(typeId).algorithm(algorithmIdx).result        = bestResult;
              matlabData.errorStruct.type(typeId).algorithm(algorithmIdx).errorStr = errorStr;

         end
     end

    % Update time and save
    matlabData.savedAt = datetime('now');
    temporaryCacheFile = [tempname(matlabDataFolder),'.mat'];
    save(temporaryCacheFile,'matlabData','-v7.3');
    [cacheMoved,cacheMessage] = movefile(temporaryCacheFile,cacheFile,'f');
    assert(cacheMoved,'Could not install cache: %s',cacheMessage);
    fprintf('Saved trained models to %s.\n',cacheFile);
end

% === 2.2 Results table and CDF plots ==============================================================
% Reports with tables and figures with cumulative distribution function for the positioning error
% considering both comparatives between configurations and algorithms.

% --- Table 2: Selected hyperparameters ------------------------------------------------------------
% createHyperparameterTable (matlab/createHyperparameterTable.m) reads the hyperparameters selected for
% every algorithm and configuration from matlabData.models and builds Table 2 of the article. Besides the
% values returned by the optimizers (Wk-NN: k, metric and weighting; SVR, MLP and GPR: kernel, activation,
% standardization, ...), it reads from the fitted x and y regressors the SVR box constraint C, the MLP
% hidden layer sizes and L2 penalty lambda, and the GPR noise SD sigma_n. It prints the table and saves,
% in results/, the CSV (table2_selectedHyperparameters.csv) and the LaTeX table of the article
% (table2_hyperparameters.tex). Columns follow the order of the paper: F-SC, F-UC, M-SC, M-UC.
% A value that cannot be read is shown as "n/a" (N/E in the LaTeX table) and the reason is printed.
% The search spaces written in the LaTeX table depend on the training conditions: with
% optimizationFlags.completeSearch = false (reduced search) the table lists only the reduced ranges, and
% with completeSearch = true (full search) only the full ranges. searchMode = 'auto' follows
% matlabData.optimizationOptions.completeSearch, which is stored with the trained models; 'reduced' or
% 'full' force the text (a warning is printed if it differs from the training conditions).
table2Options = struct();
table2Options.typeOrder    = [FSLWA_SC_ID, FSLWA_UC_ID, MONOPOLES_SC_ID, MONOPOLES_UC_ID];
table2Options.typeLabels   = TYPE_LABELS;
table2Options.algorithmIds = struct('svr', SVM_ID, 'wknn', WkNN_ID, 'mlp', NNet_ID, 'gpr', GRP_ID);
table2Options.outputFolder = resultsFolder;
table2Options.searchMode   = 'auto';                   % 'auto' (training conditions), 'reduced' or 'full'
table2Options.textColor    = "red";                    % For article revision
hyperparameterTable = createHyperparameterTable(matlabData, table2Options);

% --- Table 3: Comparative results for all algorithms and all antenna/type combinations ------------
% Table data
data    = [];
dataStd = [];
for algorithmId = ALGORITHMS_IDS
    for statisticId = 1:1:3 % [meanError, std, 90pct]
    row = [];
    rowStd = [];
      for typeId = TYPE_IDS

         if (statisticId == 1)
            row = [row matlabData.errorStruct.type(typeId).algorithm(algorithmId).errorStr.m2dErr];
         elseif (statisticId == 2)
            row = [row median(matlabData.errorStruct.type(typeId).algorithm(algorithmId).errorStr.error2D)];
         elseif(statisticId == 3)
            row = [row matlabData.errorStruct.type(typeId).algorithm(algorithmId).errorStr.p90];
         end

         if (statisticId == 1)
            rowStd = [rowStd matlabData.errorStruct.type(typeId).algorithm(algorithmId).errorStr.m2dStd];
         elseif (statisticId == 2)
            rowStd = [rowStd nan];
         elseif(statisticId == 3)
            rowStd = [rowStd nan];
         end

      end
      data = [data; row];
      dataStd = [dataStd; rowStd];
   end
end

% Table format
dt = struct();
dt.rowNames            = ["SVR" "Mean";"SVR" "Median";"SVR" "P90" ;"W$k$-NN"  "Mean" ;"W$k$-NN" "Median"; ...
                          "W$k$-NN" "P90";"MLP"  "Mean";"MLP" "Median";"MLP" "P90";"GPR"  "Mean"; ...
                          "GPR" "Median";"GPR" "P90"];
dt.columnNames         = ["Algorithm","Statistic" "Monopoles-UC", "Monopoles-SC", "FSLWA-UC", "FSLWA-SC"];
dt.valuesFormat        = ["%.2f","%.2f","%.2f","%.2f","%.2f"];
dt.dataMatrix          = data;
dt.stdMatrix           = dataStd;
dt.outputPath          = fullfile(resultsFolder,'table3_main_comparative_table.tex');
dt.tableCaption        = "Positioning error (m) for each receiver architecture and channel strategy, for the four " + ...
                          "algorithms and the eight test sessions without furniture (1,040 errors per algorithm and " + ...
                          "configuration). Mean (SD), median, and 90th percentile (P90) of the untransformed error.";
dt.tableLabel          = strcat("table3_main_comparative_table");
dt.textColor = "red"; % For article revision
dt.lineseparators      = [ 0 0 1 0 0 1 0 0 1 0 0 0];
dt.fontSize = 2;
fprintf(" Table 3: Positioning results.")
matlabTableToLatexTable(dt);
%---------------------------------------------------------------------------------------------------

% --- Figures: CDFs for all antenna/fingerprinting combinations ------------------------------------
for algorithmIdx = 1:1:4

    % Figure definition
    fig = createStyledFigure(figureStyle);

    % Plot body
    for typeId = TYPE_IDS
        cdfData = matlabData.errorStruct.type(typeId).algorithm(algorithmIdx).errorStr.error2D;
        hLine  = cdfplot(cdfData);
        hLine.Color     = pltUtils.advancePalette(typeId,:);
        hLine.LineWidth = figureStyle.dataLineWidth;
        hold on
    end

    % Plot labels
    xlim([0 5]);
    algorithmName = ALGORITHMS_LABELS(algorithmIdx);
    ax = gca;
    title(algorithmName,'Interpreter','none')
    ylabel(ax,"CDF",'Interpreter','none');
    xlabel(ax,"Error (m)",'Interpreter','none');
    lgd = legend(ax,'Monopole UC','Monopole SC','FSLWA UC','FSLWA SC','Location','NorthOutside');
    lgd.NumColumns = 4;
    applyFigureStyle(ax,figureStyle,lgd);

    % Plot save
    exportStyledFigure(fig,fullfile(resultsFolder,"cdf_" + algorithmName));
end
% --------------------------------------------------------------------------------------------------

% --- Figures: CDFs for each algorithm -------------------------------------------------------------
for typeIdx = TYPE_IDS

    % Figure definition
    fig = createStyledFigure(figureStyle);

    % Plot body
    for algorithmIdx = ALGORITHMS_IDS
        cdfData = matlabData.errorStruct.type(typeIdx).algorithm(algorithmIdx).errorStr.error2D;
        hLine  = cdfplot(cdfData);
        hLine.Color     = pltUtils.advancePalette(algorithmIdx,:);
        hLine.LineWidth = figureStyle.dataLineWidth;
        hold on
    end

    % Plot labels
    xlim([0 5]);
    typeName = TYPE_LABELS(typeIdx);
    ax = gca;
    title(typeName,'Interpreter','none')
    ylabel(ax,"CDF",'Interpreter','none');
    xlabel(ax,"Error (m)",'Interpreter','none');
    lgd = legend(ax,'SVR','W$k$-NN','MLP','GPR','Location','NorthOutside','Interpreter','latex');
    lgd.NumColumns = 4;
    applyFigureStyle(ax,figureStyle,lgd);

    % Plot save (different name, since they are used as figures in the manuscript)
    exportStyledFigure(fig,fullfile(resultsFolder,strcat("figure5_",num2str(typeIdx),"_cdf_" + typeName)));
end
% --------------------------------------------------------------------------------------------------

% === 2.3 Computational time =======================================================================
% Reports with tables and cumulative distribution plots for the computational time, for comparatives
% between configurations and algorithms.

% --- Table 9: Computational cost for UC (M = 4) and SC (M = 12) -----------------------------------
% Average each timing estimate equally over the two antenna architectures and the recorded outer
% runs. Hyperparameter selection is excluded from the training columns. Per-position inference is
% converted to ms.

for i = 1:1:4
   matlabData.models.type(i).algorithm(3).timing = matlabData.models.type(i).algorithm(3).timing.timing;
   matlabData.models.type(i).algorithm(4).timing = matlabData.models.type(i).algorithm(4).timing.timing;
end

% Table data
algorithmOrder8 = [WkNN_ID SVM_ID NNet_ID GRP_ID];
computationalCostData = nan(4,4);
for rowIdx = 1:1:4
    algorithmIdx = algorithmOrder8(rowIdx);
    for channelModeIdx = 1:1:2
        typeIds = [channelModeIdx channelModeIdx+2];
        if (algorithmIdx == WkNN_ID)
            trainingValues = [0 0 ];
        else
            trainingValues = [matlabData.models.type(typeIds(1)).algorithm(algorithmIdx).timing.FinalTrainingTime_s ...
              matlabData.models.type(typeIds(2)).algorithm(algorithmIdx).timing.FinalTrainingTime_s];
        end
        inferenceValues = [matlabData.models.type(typeIds(1)).algorithm(algorithmIdx).timing.MeanTime_s ...
           matlabData.models.type(typeIds(2)).algorithm(algorithmIdx).timing.MeanTime_s];

        if all(isfinite(trainingValues(:)))
            computationalCostData(rowIdx,channelModeIdx) = mean(trainingValues(:));
        end
        if all(isfinite(inferenceValues(:)))
            computationalCostData(rowIdx,channelModeIdx+2) = 1000*mean(inferenceValues(:));
        end
    end
end

% Table csv
table9 = array2table(computationalCostData,'VariableNames', ...
    {'TrainingUC_s','TrainingSC_s','InferenceUC_ms','InferenceSC_ms'}, ...
    'RowNames',{'Wk-NN','SVR','MLP','GRP'});
writetable(table9,fullfile(resultsFolder,'computationalCost.csv'),'WriteRowNames',true);

% Table format latex
dt = struct();
dt.rowNames            = ["Wk-NN";"SVR";"MLP";"GRP"];
dt.columnNames         = ["Algorithm", "Training time UC (s)", "Training time SC (s)", ...
    "Inference per position UC (ms)", "Inference per position SC (ms)"];
dt.valuesFormat        = ["%.2g","%.2g","%.3f","%.3f"];
dt.dataMatrix          = computationalCostData;
dt.outputPath          = fullfile(resultsFolder,'table9_computationalCost.tex');
dt.textColor = "red"; % For article revision
platformText           = sprintf('%s; MATLAB %s', computer, version);
dt.tableCaption        = sprintf(['Computational cost of the evaluated algorithms for UC ($M=4$) and SC ($M=12$) fingerprints. ', ...
    'Times are from a single run per antenna type on %s, averaged equally over monopoles and FSLWA. ', ...
    'Training excludes hyperparameter selection; inference is measured per test position. ', ...
    'W$k$-NN has no training stage.'], platformText);
dt.tableLabel          = 'tab:computationalCost';
dt.fontSize            = 2;
matlabTableToLatexTable(dt);
% --------------------------------------------------------------------------------------------------

% -- Figures: Computational time CDFs for all antenna/fingerprinting combinations ------------------
for algorithmIdx = ALGORITHMS_IDS

    % Figure definition
    fig = createStyledFigure(figureStyle);

    % Plot body
    for typeId = TYPE_IDS
        cdfData = matlabData.models.type(typeId).algorithm(algorithmIdx).timing.TestSampleTimes_s;
        hLine  = cdfplot(cdfData);
        hLine.Color     = pltUtils.advancePalette(typeId,:);
        hLine.LineWidth = figureStyle.dataLineWidth;
        hold on
    end

    % Plot labels
    algorithmName = ALGORITHMS_LABELS(algorithmIdx);
    ax = gca;
    %title(algorithmName,'Interpreter','none')
    ylabel(ax,"CDF",'Interpreter','none');
    xlabel(ax,"Time (s)",'Interpreter','none');
    lgd = legend(ax,'Monopole UC','Monopole SC','FSLWA UC','FSLWA SC','Location','NorthOutside');
    lgd.NumColumns = 4;
    applyFigureStyle(ax,figureStyle,lgd);

    % Plot save (optional, see updateOptions.exportComputationalTimeFigures)
    if updateOptions.exportComputationalTimeFigures
        exportStyledFigure(fig,fullfile(resultsFolder,"cdf_computational_time_" + algorithmName));
    else
        close(fig);
    end
end

% --- Figures: Computational time CDFs for each algorithm ------------------------------------------
for typeIdx = TYPE_IDS

    % Figure definition
    fig = createStyledFigure(figureStyle);

    % Plot body
    for algorithmIdx = ALGORITHMS_IDS
        cdfData = matlabData.models.type(typeIdx).algorithm(algorithmIdx).timing.TestSampleTimes_s;
        hLine  = cdfplot(cdfData);
        hLine.Color     = pltUtils.advancePalette(algorithmIdx,:);
        hLine.LineWidth = figureStyle.dataLineWidth;
        hold on
    end

    % Plot labels
    typeName = TYPE_LABELS(typeIdx);
    ax = gca;
    %title(typeName,'Interpreter','none')
    ylabel(ax,"CDF",'Interpreter','none');
    xlabel(ax,"Time (s)",'Interpreter','none');
    lgd = legend(ax,'SVR','W$k$-NN','MLP','GPR','Location','NorthOutside','Interpreter','latex');
    lgd.NumColumns = 4;
    applyFigureStyle(ax,figureStyle,lgd);

    % Plot save (optional, see updateOptions.exportComputationalTimeFigures)
    if updateOptions.exportComputationalTimeFigures
        exportStyledFigure(fig,fullfile(resultsFolder,"cdf_computational_time_" + typeName));
    else
        close(fig);
    end
end

%% 3 Statistical Analysis =========================================================================
% A 2-by-2 factorial mixed-effects model compares antenna architecture and channel strategy on test
% days without furniture. Algorithm is a fixed adjustment factor and position is a random intercept.
% The planned contrasts and interaction all use this same model (see section 3.3).
fprintf("  ");
fprintf("3) Statistical Analysis");

% 3.1 Create table and linear mixed-effects model --------------------------------------------------
LOG_ERROR_OFFSET = 0.01;

%  === Create table with all data for the model ===
errorTable = localBuildAnalysisTable(matlabData, updateOptions.noFurnitureCampaignIds);

% Log error is calculated
errorTable.logError = log(errorTable.error + LOG_ERROR_OFFSET);

% Model definition and training (using Satterthwaite approximation)
model = fitlme(errorTable, 'logError ~ antenna*channelMode + algorithm + (1|positionID)', 'FitMethod', 'REML', 'DummyVarCoding', 'effects');

% === Display model coefficients ===
 beta  = fixedEffects(model);
 names = model.CoefficientNames;
 fprintf('\nFIXED EFFECTS\n');
 fprintf('---------------------------------------------\n');
 for i = 1:numel(beta)
    fprintf('%-40s = %+.8f\n', names{i}, beta(i));
 end

 % Extract the coefficients
 beta = fixedEffects(model);
 names = string(model.CoefficientNames);
 modelEquation = string(sprintf('log(e + 0.01) = %.8f', beta(1)));
 for i = 2:numel(beta)
    modelEquation = strcat(string(modelEquation),string(sprintf(' %+.8f * %s', beta(i), names(i))));
 end
 modelEquation = modelEquation + " + u_p + epsilon";

 % Display the complete equation
 disp('\nFITTED MODEL EQUATION\n');
 disp(modelEquation);

 % Position random intercepts are estimated but not displayed (one per position)
 [~, ~, randomStats] = randomEffects(model);

 % Extract the covariance parameters
 [Psi, sigma2] = covarianceParameters(model);
 sigma2_p = Psi{1}(1,1);
 ICC = sigma2_p / (sigma2_p + sigma2);

 fprintf('\nVARIANCE COMPONENTS\n');
 fprintf('Position variance:      %.8f\n', sigma2_p);
 fprintf('Residual variance:      %.8f\n', sigma2);
 fprintf('Position standard dev.: %.8f\n', sqrt(sigma2_p));
 fprintf('Residual standard dev.: %.8f\n', sqrt(sigma2));
 fprintf('ICC:                    %.8f\n', ICC);

 % Residual summary by configuration (the empirical SDs quoted in the manuscript model description)
 % residuals(model) returns the conditional residuals: observed log(e + 0.01) minus the model prediction,
 % which includes the position random intercept. The four configurations (antenna x channel mode) are
 % fully contained in the fixed effects, so the mean residual of every configuration is numerically zero.
 residualValues = residuals(model);
 [configGroup, configNames] = findgroups(errorTable.configuration);
 residualSummary = table(configNames, ...
     splitapply(@numel, residualValues, configGroup), ...
     splitapply(@mean,  residualValues, configGroup), ...
     splitapply(@std,   residualValues, configGroup), ...
     'VariableNames', {'configuration', 'observations', 'meanResidual', 'sdResidual'});

 fprintf('\nRESIDUALS BY CONFIGURATION (log(e + 0.01) scale)\n');
 disp(residualSummary);
 residualNotes = { ...
     'How to read this table:', ...
     '  - Residual = observed log(e + 0.01) minus the model prediction, including the position random intercept.', ...
     '  - meanResidual is numerically zero in every configuration because the fixed effects contain the four', ...
     '    antenna x channel-mode combinations; this supports the manuscript sentence on residual means.', ...
     '  - sdResidual is the empirical standard deviation (N-1 normalization) of the residuals of each configuration,', ...
     '    i.e. the values quoted in the manuscript as the empirical residual standard deviations.', ...
     '  - The reference model assumes one common residual variance. Clearly different SDs between configurations', ...
     '    are examined with the sensitivity models that allow unequal residual variances.'};
 disp(strjoin(residualNotes, newline));

 % Complete encoding matrix
 fixedDesign = full(designMatrix(model, 'Fixed'));
 analysis = struct;
 analysis.data = errorTable;
 analysis.model = model;

% 3.2 === ANOVA analysis ===
% --- ANOVA table (output: table4_anova.tex) -------------------------------------------------------
analysis.anova = anova(model, 'DFMethod', 'satterthwaite');

dt = struct();
dt.rowNames            = ["Algorithm";"Antenna Type";"Channel Strategy";"Antenna x Channel"];
dt.columnNames         = ["Effect","F","df\_1","df\_2","p-val"];
dt.valuesFormat        = ["%.3f","%.3f","%.3f","%.3f"];
dt.dataMatrix          = [analysis.anova.FStat(2:end), analysis.anova.DF1(2:end), analysis.anova.DF2(2:end), analysis.anova.pValue(2:end)];
dt.outputPath          = fullfile(resultsFolder,'table4_anova.tex');
dt.textColor = "red"; % For article revision
dt.tableCaption        = 'Marginal ANOVA tests for the fixed effects.';
dt.tableLabel          = 'tab:anova';
dt.fontSize            = 2;
matlabTableToLatexTable(dt);
% --------------------------------------------------------------------------------------------------

% === 3.3 Planned contrasts ===
% Table 4: Planned contrasts and architecture-by-channel interaction.
% Only test campaigns without furniture are included. All contrasts come from the same
% factorial LME; the three competitor/reference p-values form one Holm family. The separate
% interaction p-value is unadjusted. Timing repetitions do not add statistical observations.

% Model codification for each configuration
configurationDesign = zeros(4, size(fixedDesign, 2));
for typeId = TYPE_IDS

  algorithmDesign = zeros(4, size(fixedDesign, 2));
  for algorithmIdx = ALGORITHMS_IDS

      % Only rows with selected algorithm and configuration
      rows = errorTable.configuration == TYPE_LABELS(typeId) & ...
          string(errorTable.algorithm) == ALGORITHMS_LABELS(algorithmIdx);

      cellDesign = unique(fixedDesign(rows, :), 'rows');
      if size(cellDesign, 1) ~= 1
          error('MAIN:UnexpectedFixedDesign', ...
              'The fixed-effects design varies within a configuration/algorithm cell.');
      end
      algorithmDesign(algorithmIdx, :) = cellDesign;
  end

  configurationDesign(typeId, :) = mean(algorithmDesign, 1);
end

contrastLabels = ["Monopoles-UC vs. FSLWA-SC";"Monopoles-SC vs. FSLWA-SC";"FSLWA-UC vs. FSLWA-SC"];
contrasts = cell(3, 1);
for contrastIdx = 1:3
  contrastVector = configurationDesign(contrastIdx, :) - configurationDesign(4, :);
  contrasts{contrastIdx} = localEvaluateConfigurationContrast( ...
      model, contrastVector, TYPE_LABELS(contrastIdx), ...
      contrastLabels(contrastIdx), true);
end
contrasts = vertcat(contrasts{:});
contrasts.holmP = localHolmAdjustedP(contrasts.rawP);

% The ratio of SC benefits is (FSLWA-UC/FSLWA-SC)/(Monopoles-UC/Monopoles-SC).
interactionVector = configurationDesign(3, :) - configurationDesign(4, :) - ...
  configurationDesign(1, :) + configurationDesign(2, :);
interaction = localEvaluateConfigurationContrast(model, interactionVector, ...
  "interaction", "Architecture-by-channel interaction", false);

analysis.contrasts = contrasts;
analysis.interaction = interaction;
analysis.configurationDesign = configurationDesign;
analysis.TYPE_LABELS = TYPE_LABELS;
analysis.logErrorOffset = LOG_ERROR_OFFSET;
analysis.campaignIds = unique(str2double(string(errorTable.campaignID))).';
analysis.sampleCount = numel(unique(errorTable.sampleID));
analysis.positionCount = numel(unique(errorTable.positionID));

section2AnalysisData   = analysis.data;
section2AnalysisModel  = analysis.model;
plannedContrastResults = analysis.contrasts;
interactionResults     = analysis.interaction;

% --- Table 5: Planned contrasts -------------------------------------------------------------------
table4Results   = [plannedContrastResults; interactionResults];
table4Results.pValueType = [repmat("Holm (three planned contrasts)", 3, 1); "Unadjusted"];
disp(table4Results);
writetable(table4Results, fullfile(resultsFolder, 'plannedContrasts.csv'));
table4Text = strings(4, 5);
table4Text(:, 1) = compose('%.3f', table4Results.ratio);
table4Text(:, 2) = compose('%.3f--%.3f', table4Results.ratioLower, table4Results.ratioUpper);
table4Text(1:3, 3) = compose('%.1f', plannedContrastResults.reductionPercent);
table4Text(1:3, 4) = compose('%.1f--%.1f', ...
    plannedContrastResults.reductionLower, plannedContrastResults.reductionUpper);
table4Text(1:3, 5) = localFormatStatisticalP(plannedContrastResults.holmP);
table4Text(4, 3:4) = "-";
table4Text(4, 5) = localFormatStatisticalP(interactionResults.rawP) + "*";

dt = struct;
dt.rowNames = table4Results.label;
dt.columnNames = ["Contrast", "Ratio R", "95% CI of R","Reduction (%)", "95% CI (%)", "Holm p"];
dt.dataMatrix = table4Text;
dt.outputPath = fullfile(resultsFolder, 'table5_plannedContrasts.tex');
dt.tableCaption = sprintf([ ...
    'Planned contrasts using FSLWA-SC as the reference configuration, with pointwise ' ...
    '95\\%% confidence intervals, for test campaigns without furniture. Ratios compare ' ...
    'geometric means of error + %.3g m, adjusted for algorithm, with a position random ' ...
    'intercept. Reduction = 100(1 - 1/R). The three planned p-values are Holm-adjusted. ' ...
    'The interaction is (FSLWA-UC/FSLWA-SC)/(Monopoles-UC/Monopoles-SC); its p-value ' ...
    '(*) is unadjusted, and a percent reduction is not assigned to it.'], ...
    updateOptions.logErrorOffset);
dt.tableLabel = 'tab:plannedContrasts';
dt.textColor = "red"; % For article revision
dt.fontSize = 2;
localWriteMixedLatexTable(dt);
% --------------------------------------------------------------------------------------------------

T = analysis.data;
model = analysis.model;
anovaTable = analysis.anova;
meanTable = groupsummary(T,{'antenna','channelMode'},{'mean','std','median'},'error');
resultsContrast = analysis.contrasts;
resultsContrast.significant = resultsContrast.holmP < 0.05 & resultsContrast.ratio > 1;

% 3.4 Robustness of statistical inference ----------------------------------------------------------
% Save runStatisticalRobustness.m beside MAIN or in the functions folder.
% The original positioning models and error table are reused; only LME models are refitted.
robustness = runStatisticalRobustness(analysis, resultsFolder);


%% 4 Database degradation and effect of obstacles ===================================================
% In the previous block, the models were tested using data from all test days (without furniture).
% In this section, we compute the results for each day independently.  Data from each day are
% identified using the |campaignId| variable, whose value corresponds  to the number of days elapsed
% since the training data were collected. These results are used in the following block to generate
% the outputs for the temporal degradation analysis, both with and without obstacles.
fprintf("  ");
fprintf("4 Database degradation and effect of obstacles");

% === 4.1 Estimations and error for each test set independently ====================================
try
    resultsMonopolesUc           = [];
    resultsMonopolesUcStd        = [];
    resultsMonopolesSc           = [];
    resultsMonopolesScStd        = [];
    resultsFlwaUc                = [];
    resultsFlwaUcStd             = [];
    resultsFlwaSc                = [];
    resultsFlwaScStd             = [];
    flags.campaignsIds = [1 8 15 22 29 51 86 94 150 220 290 510 940];

    for campaignId = flags.campaignsIds
        for typeId = TYPE_IDS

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

            % Filter only the requested campaign
            bool       = ismember(outputTest(:,4),campaignId);
            inputTest  = inputTest(bool,:);
            outputTest = outputTest(bool,:);

            % Only coordinates
            outputTraining = outputTraining(:, 1:3);
            outputTest     = outputTest(:, 1:3);

            % Comparison
            flags.measureComputationalTime = true;
            flags.completeSearch           = false;
            flags.allowXYZvariability      = false;
            flags.maxTime                  = 5;

            % Estimations  and errors
            estimations = matlabData.models.type(typeId).algorithm(1).model(inputTest);
            errorSvm    = computePositioningError(estimations, outputTest);
            estimations = matlabData.models.type(typeId).algorithm(2).model(inputTest);
            errorWkNN   = computePositioningError(estimations, outputTest);
            estimations = matlabData.models.type(typeId).algorithm(3).model(inputTest);
            errorNNet   = computePositioningError(estimations, outputTest);
            estimations = matlabData.models.type(typeId).algorithm(4).model(inputTest);
            errorGpr    = computePositioningError(estimations, outputTest);

            switch typeId
                case 1
                    resultsMonopolesUc    = [resultsMonopolesUc;    errorSvm.m2dErr errorWkNN.m2dErr errorNNet.m2dErr errorGpr.m2dErr];
                    resultsMonopolesUcStd = [resultsMonopolesUcStd; errorSvm.m2dStd  errorWkNN.m2dStd  errorNNet.m2dStd  errorGpr.m2dStd];
               case 2
                    resultsMonopolesSc    = [resultsMonopolesSc;    errorSvm.m2dErr errorWkNN.m2dErr errorNNet.m2dErr errorGpr.m2dErr];
                    resultsMonopolesScStd = [resultsMonopolesScStd; errorSvm.m2dStd  errorWkNN.m2dStd  errorNNet.m2dStd  errorGpr.m2dStd];
               case 3
                    resultsFlwaUc    = [resultsFlwaUc;    errorSvm.m2dErr errorWkNN.m2dErr errorNNet.m2dErr errorGpr.m2dErr];
                    resultsFlwaUcStd = [resultsFlwaUcStd; errorSvm.m2dStd  errorWkNN.m2dStd  errorNNet.m2dStd  errorGpr.m2dStd];
               case 4
                    resultsFlwaSc    = [resultsFlwaSc;    errorSvm.m2dErr errorWkNN.m2dErr errorNNet.m2dErr errorGpr.m2dErr];
                    resultsFlwaScStd = [resultsFlwaScStd; errorSvm.m2dStd  errorWkNN.m2dStd errorNNet.m2dStd  errorGpr.m2dStd];
            end
        end
    end
catch ME
   disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

% 4.2 === Performance degradation with time (no furniture) =========================================
days = updateOptions.noFurnitureCampaignIds;
[hasCampaign,idx] = ismember(days,flags.campaignsIds);
assert(all(hasCampaign),'A requested no-furniture day is absent from the per-campaign results.');

% --- Figure: Time degradation for each algorithm --------------------------------------------------
for algorithmIdx = ALGORITHMS_IDS

    algorithmName = ALGORITHMS_LABELS(algorithmIdx);

    % Select days actually used in the plot
    daysSelected = days(:);

    % === Figure: Days without furniture ===

    % Fig definition
    fig = createStyledFigure(figureStyle);
    ax  = axes(fig);
    hold(ax,'on');

    % Plot body (order: Monopoles UC, Monopoles SC, FSLWA UC, FSLWA SC)
    timeResults = {resultsMonopolesUc, resultsMonopolesSc, resultsFlwaUc, resultsFlwaSc};
    for typeId = TYPE_IDS
        plot(ax, daysSelected, timeResults{typeId}(idx,algorithmIdx), '-*', ...
            'Color', pltUtils.advancePalette(typeId,:), 'MarkerSize', figureStyle.markerSize, ...
            'LineWidth', figureStyle.dataLineWidth);
    end

    % Plot labels
    grid(ax, 'on');
    box(ax, 'on');
    xlabel(ax, 'Days', 'Interpreter','none');
    ylabel(ax, 'Error (m)', 'Interpreter','none');
    lgd = legend(ax,'Monopole UC','Monopole SC','FSLWA UC','FSLWA SC','Location','northoutside', ...
        'Interpreter','none');
    lgd.NumColumns = 2;
    applyFigureStyle(ax,figureStyle,lgd);

    % Figure save
    exportStyledFigure(fig,fullfile(resultsFolder,sprintf('timeEvolution_%s',algorithmName)));

    % --- Table: Time degradation (days without furniture) ---------------------------------------

    % Table data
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


    % Table format
    dt.rowNames = ["Monopoles UC"; "Monopoles SC";"FSLWA UC"; "FSLWA SC"];
    dt.columnNames = ["Configuration","Error day 1","Error day 94","Increase","Slope (m/day)"];
    dt.valuesFormat = ["%.2f","%.2f","%.2f","%.2f"];
    dt.dataMatrix   = data;
    dt.outputPath = fullfile(resultsFolder,sprintf("timeEvolution_%s.tex", algorithmName));
    dt.tableCaption = "";
    dt.tableLabel   = "timeEvolution";
    dt.fontSize     = 2;
    matlabTableToLatexTable(dt);
    % ----------------------------------------------------------------------------------------------

end

% 4.3 === Performance degradation with changes in environment (furniture) ==========================
days = updateOptions.furnitureCampaignIds / 10;
[hasNoFurniture,idxNoFur] = ismember(days,flags.campaignsIds);
[hasFurniture,idxFur] = ismember(updateOptions.furnitureCampaignIds,flags.campaignsIds);
assert(all(hasNoFurniture) && all(hasFurniture),'The furniture plot requires both conditions for every requested day.');

% --- Figure: FSLWA-SC with Wk-NN ------------------------------------------------------------------
% Figure definition
fig = createStyledFigure(figureStyle);
ax  = axes(fig);
hold(ax,'on');

% Figure body
plot(ax,days,resultsFlwaSc(idxNoFur,WkNN_ID),'-*','Color',pltUtils.advancePalette(1,:), ...
    'MarkerSize',figureStyle.markerSize,'LineWidth',figureStyle.dataLineWidth);
plot(ax,days,resultsFlwaSc(idxFur,WkNN_ID),'-*','Color',pltUtils.advancePalette(2,:), ...
    'MarkerSize',figureStyle.markerSize,'LineWidth',figureStyle.dataLineWidth);

% Figure labels
xlabel(ax,"Days",'Interpreter','none');
ylabel(ax,"Error (m)",'Interpreter','none');
lgd = legend(ax,'No obstacles','Obstacles','Location','NorthOutside','Interpreter','none');
lgd.NumColumns = 2;
applyFigureStyle(ax,figureStyle,lgd);

% Figure export
exportStyledFigure(fig,fullfile(resultsFolder,'figure9_Analysis_obstacles'));

% 4.3.1 === Furniture robustness: Descriptive results and planned contrasts ===
% Use the original Section 2.1 predictions from models calibrated on day 0. Furniture
% campaign IDs encode physical days multiplied by ten: 150, 220, 290, 510, and 940.
% All four algorithms are pooled. The reference configuration is FSLWA-SC.
analysisFurniture = localFitConfigurationAnalysis(localBuildAnalysisTable(matlabData, updateOptions.furnitureCampaignIds),updateOptions.logErrorOffset);
furnitureResults  = localBuildFurnitureSummary(analysisFurniture);
disp(furnitureResults);
writetable(furnitureResults, fullfile(resultsFolder, 'furnitureRobustnessTable.csv'));

% --- Table 8: Arithmetic summaries and model-based ratios ---------------------------------

% Table data
furnitureText = strings(4, 6);
furnitureText(:, 1) = compose('%.2f (%.2f)', furnitureResults.meanError, furnitureResults.sdError);
furnitureText(:, 2) = compose('%.2f', furnitureResults.medianError);
furnitureText(:, 3) = compose('%.2f', furnitureResults.p90Error);
furnitureText(1, 4) = "Reference";
furnitureText(1, 5:6) = "-";
furnitureText(2:4, 4) = compose('%.3f (%.3f--%.3f)', ...
    furnitureResults.ratio(2:4), furnitureResults.ratioLower(2:4), furnitureResults.ratioUpper(2:4));
furnitureText(2:4, 5) = compose('%.1f', furnitureResults.reductionPercent(2:4));
furnitureText(2:4, 6) = localFormatStatisticalP(furnitureResults.holmP(2:4));

% Table export
dt = struct;
dt.rowNames = furnitureResults.label;
dt.columnNames = ["Configuration", "Mean (SD) (m)", "Median (m)", "P90 (m)", ...
    "Ratio R (95% CI)", "Reduction (%)", "Holm p"];
dt.dataMatrix = furnitureText;
dt.outputPath = fullfile(resultsFolder, 'table8_furnitureRobustnessTable.tex');
dt.tableCaption = sprintf([ ...
    'Positioning results for the test campaigns with furniture, pooled over the four ' ...
    'algorithms using the original day-0 calibration models. Descriptive statistics use ' ...
    'untransformed errors. Ratios and pointwise 95\\%% confidence intervals are derived ' ...
    'from one factorial mixed-effects model of log(error + %.3g m), with algorithm ' ...
    'adjustment and a position random intercept; FSLWA-SC is the reference. ' ...
    'Reduction = 100(1 - 1/R). Holm correction applies to the three planned contrasts.'], ...
    updateOptions.logErrorOffset);
dt.tableLabel = 'tab:furnitureRobustness';
dt.fontSize = 2;
dt.textColor = "red"; % For article revision
localWriteMixedLatexTable(dt);

%% 5 Measurement time effect =======================================================================
% In this section we reduce the number of samples considered to create the test fingerprint to
% analyze if FSLWA can maintain the same level of accuracy using fewer measurements.
fprintf("   ");
fprintf(" 5 Measurement time effect");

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

            % Filter only campaigns without furniture
            campaignsIds = [1 8 15 22 29 51 86 94];
            bool          = ismember(outputTest(:,4),campaignsIds);
            inputTest     = inputTest(bool,:);
            outputTest    = outputTest(bool,:);

            % Only coordinates
            outputTest  = outputTest(:, 1:3);

            % Estimations and error (using only WkNN)
            estimations = matlabData.models.type(typeId).algorithm(2).model(inputTest);
            error = computePositioningError(estimations, outputTest);
            resultsAvg(typeId,measurementTimeIdx) = error.m2dErr;
            resultsStd(typeId,measurementTimeIdx) = error.m2dStd;

        end
    end
catch ME
     disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
end

% --- Figure: Measurement time effect --------------------------------------------------------------
% Fig definition
fig = createStyledFigure(figureStyle);
ax  = axes(fig);
hold(ax,'on');

% Fig body
xVals = 1:8;
for typeId = TYPE_IDS
    plot(ax, xVals, resultsAvg(typeId,:), '-*', 'Color', pltUtils.advancePalette(typeId,:), ...
        'MarkerSize', figureStyle.markerSize, 'LineWidth', figureStyle.dataLineWidth);
end

% Fig labels
grid(ax, 'on');
box(ax, 'on');
xlabel(ax, '# Measurements', 'Interpreter','none');
ylabel(ax, 'Error (m)', 'Interpreter','none');
lgd = legend(ax,'Monopoles UC','Monopoles SC','FSLWA UC','FSLWA SC','Location','northoutside', ...
    'Interpreter','none');
lgd.NumColumns = 2;
applyFigureStyle(ax,figureStyle,lgd);

% Fig export
exportStyledFigure(fig,fullfile(resultsFolder,'figure8_measurementTime'));

%% 6) RSS representation (Heatmaps) ================================================================
% ==================================================================================================
fprintf("   ");
fprintf("6 RSS representation (Heatmaps) ");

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

    % Plot heatmap (Article Figures 6 and 7)
    heatmaps = plotRSSHeatmapsGrid(plotName,inputTraining, outputTraining(:,1:2), 0.5,'natural',label,figureStyle);
 end

%% 7 Single-channel fingerprinting with Wk-NN (Table A2)
% ==================================================================================================
% This supplementary experiment uses the original full-measurement fingerprints, rebuilt here from
% the COLF databases. The variables created in Section 5 are not reused, because that section
% overwrites the fingerprint matrices after limiting the number of RSS measurements. Each of the six
% fingerprint modes (monopoles and FSLWA, channels 37, 38 and 39) is optimized independently using
% only the calibration data; all are evaluated on the same test sessions without furniture.
%
% The results are stored in matlabData.singleChannelAnalysis. If they are already available (for
% instance, loaded from the cache), nothing is recomputed and only the figures are generated.
fprintf("           ");
fprintf(" 7 Single-channel fingerprinting with Wk-NN ");

MONOPOLES  = 1;
FSLWA      = 2;
CHANNEL_37 = 37;
CHANNEL_38 = 38;
CHANNEL_39 = 39;
CONFIGURATION_TYPES = [MONOPOLES CHANNEL_37; MONOPOLES CHANNEL_38; MONOPOLES CHANNEL_39;
                       FSLWA CHANNEL_37; FSLWA CHANNEL_38; FSLWA CHANNEL_39];
CONFIGURATION_TYPES_LABELS = ["MONOPOLES - Ch 37", "MONOPOLES - Ch 38", "MONOPOLES - Ch 39", ...
   "FSLWA - Ch 37","FSLWA - Ch 38","FSLWA - Ch 39"];
ANTENNA_LABELS  = ["Monopoles","FSLWA"];   % Indexed with MONOPOLES and FSLWA
nConfigurations = size(CONFIGURATION_TYPES,1);

% Algorithms evaluated in this section (use ALGORITHMS_IDS to evaluate the four of them)
singleChannelAlgorithms = WkNN_ID;

% === Check: are the single-channel results already available? ===
singleChannelAvailable = localSingleChannelResultsAvailable(matlabData, nConfigurations, ...
    singleChannelAlgorithms);
if ~updateOptions.runSingleChannelStudy
    fprintf(' Single-channel study disabled (updateOptions.runSingleChannelStudy = false).\n');
elseif singleChannelAvailable
    fprintf(' Single-channel results already available in matlabData; training is skipped.\n');
end

% === Fingerprints, training and testing (only if the results are not available) ===
if updateOptions.runSingleChannelStudy && ~singleChannelAvailable
    try

        % Channel separation fingerprints. New flags, so no sample limit from Section 5 is inherited.
        scFlags = struct();
        scFlags.separateFrequencies = true;
        fslwaScFull     = colfToFingerprintingMatrices(flwaDb,scFlags);
        monopolesScFull = colfToFingerprintingMatrices(monopolesDb,scFlags);

        % One data set for each antenna and channel
        singleChannelDataSets = cell(1,nConfigurations);
        for typeId = 1:1:nConfigurations

            % Antenna type
            switch (CONFIGURATION_TYPES(typeId,1))
                case MONOPOLES
                    db = monopolesScFull;
                case FSLWA
                    db = fslwaScFull;
            end

            % Channel: columns of the SC fingerprint associated with the channel
            switch (CONFIGURATION_TYPES(typeId,2))
                case CHANNEL_37
                    channelFilter = 1:3:10;
                case CHANNEL_38
                    channelFilter = 2:3:11;
                case CHANNEL_39
                    channelFilter = 3:3:12;
            end

            % Only campaigns without furniture are used for testing
            referenceTest = db.target(1).dbType(TEST_ID).referenceMatrix;
            noFurniture   = ismember(referenceTest(:,4),updateOptions.noFurnitureCampaignIds);

            % The channel filter is applied to each RSS matrix
            singleChannelDataSets{typeId}.inputTraining  = db.target(1).dbType(TRAINING_ID).featureMatrix(:,channelFilter);
            singleChannelDataSets{typeId}.outputTraining = db.target(1).dbType(TRAINING_ID).referenceMatrix(:,1:3);
            singleChannelDataSets{typeId}.inputTest      = db.target(1).dbType(TEST_ID).featureMatrix(noFurniture,channelFilter);
            singleChannelDataSets{typeId}.outputTest     = referenceTest(noFurniture,1:3);
        end

        % Training options
        singleChannelFlags = optimizationFlags;
        singleChannelFlags.rngSeed    = updateOptions.singleChannelSeed;
        singleChannelFlags.randomSeed = singleChannelFlags.rngSeed;

        % Models are trained and tested. The structure is assigned to matlabData only if all the
        % configurations succeed, so incomplete results are never stored.
        singleChannelAnalysis = struct();
        for typeId = 1:1:nConfigurations
            inputs = singleChannelDataSets{typeId};
            for algorithmIdx = singleChannelAlgorithms

                rng(singleChannelFlags.rngSeed,'twister');
                fprintf(' -> single-channel configuration %d/%d (%s), algorithm %d/4.\n', ...
                    typeId,nConfigurations,CONFIGURATION_TYPES_LABELS(typeId),algorithmIdx);

                switch algorithmIdx
                    case SVM_ID
                        [~,bestResult,model,params,errorStr,timing] = ...
                            optimizeSvmFingerprintingPositioning(inputs.inputTraining,inputs.inputTest, ...
                            inputs.outputTraining,inputs.outputTest,singleChannelFlags);
                    case WkNN_ID
                        [~,bestResult,model,params,errorStr,timing] = ...
                            optimizeWknnFingerprintingPositioning(inputs.inputTraining,inputs.inputTest, ...
                            inputs.outputTraining,inputs.outputTest,singleChannelFlags);
                    case NNet_ID
                        [~,bestResult,model,params,errorStr,timing] = ...
                            optimizeNeuralNetworkFingerprintingPositioning(inputs.inputTraining,inputs.inputTest, ...
                            inputs.outputTraining,inputs.outputTest,singleChannelFlags);
                    case GRP_ID
                        [~,bestResult,model,params,errorStr,timing] = ...
                            optimizeGaussianProcessFingerprintingPositioning(inputs.inputTraining,inputs.inputTest, ...
                            inputs.outputTraining,inputs.outputTest,singleChannelFlags);
                    otherwise
                        assert(false,'Unknown algorithm index: %d.',algorithmIdx);
                end

                % Store the results of this configuration and algorithm
                singleChannelAnalysis.models.type(typeId).algorithm(algorithmIdx).model  = model;
                singleChannelAnalysis.models.type(typeId).algorithm(algorithmIdx).param  = params;
                singleChannelAnalysis.models.type(typeId).algorithm(algorithmIdx).timing = timing;
                singleChannelAnalysis.models.type(typeId).algorithm(algorithmIdx).result = bestResult;
                singleChannelAnalysis.models.type(typeId).algorithm(algorithmIdx).error  = errorStr;
            end
        end
        matlabData.singleChannelAnalysis = singleChannelAnalysis;

        % Save in the cache. The new results are added to the file stored on disk, not to the
        % workspace variable, because Section 2.3 modifies the timing fields of matlabData in memory.
        cachedData = load(cacheFile,'matlabData');
        cachedData.matlabData.singleChannelAnalysis = matlabData.singleChannelAnalysis;
        cachedData.matlabData.savedAt = datetime('now');
        temporaryCacheFile = [tempname(matlabDataFolder),'.mat'];
        save(temporaryCacheFile,'-struct','cachedData','-v7.3');
        [cacheMoved,cacheMessage] = movefile(temporaryCacheFile,cacheFile,'f');
        assert(cacheMoved,'Could not install cache: %s',cacheMessage);
        fprintf('Saved single-channel results to %s.\n',cacheFile);

    catch ME
        disp(getReport(ME, 'extended', 'hyperlinks', 'on'));
    end

    % Results of this run (the figures below are skipped if they are incomplete)
    singleChannelAvailable = localSingleChannelResultsAvailable(matlabData, nConfigurations, ...
        singleChannelAlgorithms);
end

% --- Figures: CDFs for each channel, antenna type and algorithm -----------------------------------
% One figure for each antenna type and algorithm, with the CDFs of channels 37, 38 and 39.
if updateOptions.runSingleChannelStudy && singleChannelAvailable
    for antennaIdx = [MONOPOLES FSLWA]

        % Configurations (channels) of this antenna type
        typeIds = find(CONFIGURATION_TYPES(:,1) == antennaIdx).';
        channelNames = cellstr("Ch " + string(CONFIGURATION_TYPES(typeIds,2))).';

        for algorithmIdx = singleChannelAlgorithms

            % Figure definition
            fig = createStyledFigure(figureStyle);

            % Plot body (channels 37, 38 and 39)
            for channelIdx = 1:1:numel(typeIds)
                result = matlabData.singleChannelAnalysis.models.type(typeIds(channelIdx)).algorithm(algorithmIdx);
                hLine  = cdfplot(result.error.error2D);
                hLine.Color     = pltUtils.advancePalette(channelIdx,:);
                hLine.LineWidth = figureStyle.dataLineWidth;
                hold on
            end

            % Plot labels
            xlim([0 5]);
            figureName = ANTENNA_LABELS(antennaIdx) + " - " + ALGORITHMS_LABELS(algorithmIdx);
            ax = gca;
            title(figureName,'Interpreter','none')
            ylabel(ax,"CDF",'Interpreter','none');
            xlabel(ax,"Error (m)",'Interpreter','none');
            lgd = legend(ax,channelNames,'Location','NorthOutside','Interpreter','none');
            lgd.NumColumns = numel(typeIds);
            applyFigureStyle(ax,figureStyle,lgd);

            % Plot save
            exportStyledFigure(fig,fullfile(resultsFolder,"cdf_singleChannel_" + ...
                ANTENNA_LABELS(antennaIdx) + "_" + ALGORITHMS_LABELS(algorithmIdx)));
        end
    end
end

%% Move results to latex folder
%% ================================================================================================
resultsFolder  = fullfile(pwd,'results');
heatmapsFolder = fullfile(resultsFolder,'Heatmaps');
figuresFolder  = fullfile(resultsFolder,'Article_figures');
tablesFolder   = fullfile(resultsFolder,'Article_tables');

mkdir(figuresFolder);
mkdir(tablesFolder);

tableFiles = {'table3_main_comparative_table.tex','table4_anova.tex', ...
    'table5_plannedContrasts.tex','table6_robustness.tex', ...
    'table7_algorithmContrasts.tex','table8_furnitureRobustnessTable.tex', ...
    'table9_computationalCost.tex'};

figureFiles = {'figure8_measurementTime.pdf','figure9_Analysis_obstacles.pdf', ...
    'figure5_1_cdf_Monopoles-UC.pdf','figure5_2_cdf_Monopoles-SC.pdf', ...
    'figure5_3_cdf_FSLWA-UC.pdf','figure5_4_cdf_FSLWA-SC.pdf'};

heatmapFiles = {'figure6_Port_1___FSLWA1___Ch_37.pdf','figure6_Port_1___FSLWA1___Ch_38.pdf', ...
    'figure6_Port_1___FSLWA1___Ch_39.pdf','figure7_Monopole_1___Ch_37.pdf', ...
    'figure7_Monopole_1___Ch_38.pdf','figure7_Monopole_1___Ch_39.pdf'};

for k = 1:numel(tableFiles)
    copyfile(fullfile(resultsFolder,tableFiles{k}), fullfile(tablesFolder,tableFiles{k}));
end
for k = 1:numel(figureFiles)
    copyfile(fullfile(resultsFolder,figureFiles{k}), fullfile(figuresFolder,figureFiles{k}));
end
for k = 1:numel(heatmapFiles)
    copyfile(fullfile(heatmapsFolder,heatmapFiles{k}), fullfile(figuresFolder,heatmapFiles{k}));
end

%% Local functions used only by this MAIN script
% ==================================================================================================
% ==================================================================================================


function localWriteMixedLatexTable(dt)
%LOCALWRITEMIXEDLATEXTABLE Write formatted confidence intervals and p-values as LaTeX cells.
%
%   The existing numerical exporter cannot format string-valued cells. This
%   local writer uses the same rowNames/columnNames/dataMatrix/caption fields.
%   Cell contents are plain text and escaped here; the caption may contain LaTeX.
%   Optional dt.textColor (e.g. 'red') colors the caption and all the table text.
%   Requires \usepackage{xcolor} in the LaTeX document.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    cells = string(dt.dataMatrix);
    rowNames = string(dt.rowNames(:));
    headers = string(dt.columnNames(:).');

    % Optional color for all the LaTeX text (empty = default color)
    textColor = "";
    if isfield(dt,'textColor')
        textColor = string(dt.textColor);
    end

    assert(numel(rowNames) == size(cells,1) && numel(headers) == size(cells,2)+1, ...
        'Mixed table dimensions do not match its row/column labels.');
    [fileId,message] = fopen(dt.outputPath,'w','n','UTF-8');
    assert(fileId >= 0,'Could not open LaTeX output: %s',message);
    closeFile = onCleanup(@() fclose(fileId)); %#ok<NASGU>

    % Caption (colored if textColor is set)
    captionText = char(dt.tableCaption);
    if strlength(textColor) > 0
        captionText = ['\textcolor{',char(textColor),'}{',captionText,'}'];
    end

    fprintf(fileId,'%s\n','\begin{table}[htbp]');
    fprintf(fileId,'%s\n',['\caption{',captionText,'}']);
    fprintf(fileId,'%s\n',['\label{',char(dt.tableLabel),'}']);
    fprintf(fileId,'%s\n','\centering');
    fprintf(fileId,'%s\n','\scriptsize');
    if strlength(textColor) > 0
        fprintf(fileId,'%s\n',['\color{',char(textColor),'}']);
    end
    fprintf(fileId,'%s\n',['\begin{tabular}{l',repmat('c',1,size(cells,2)),'}']);
    fprintf(fileId,'%s\n','\toprule');
    fprintf(fileId,'%s\n',[char(strjoin(localEscapeLatex(headers),' & ')), ' \\']);
    fprintf(fileId,'%s\n','\midrule');
    for rowIdx = 1:size(cells,1)
        row = [rowNames(rowIdx),cells(rowIdx,:)];
        fprintf(fileId,'%s\n',[char(strjoin(localEscapeLatex(row),' & ')), ' \\']);
    end
    fprintf(fileId,'%s\n','\bottomrule');
    fprintf(fileId,'%s\n','\end{tabular}');
    fprintf(fileId,'%s\n','\end{table}');
end

function textValue = localEscapeLatex(textValue)
%LOCALESCAPELATEX Escape LaTeX-reserved characters in plain text.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    textValue = string(textValue);
    % Placeholders prevent later brace replacements from modifying inserted commands.
    textValue = replace(textValue,'\','LATEXBACKSLASHPLACEHOLDER');
    textValue = replace(textValue,"{",'\{');
    textValue = replace(textValue,"}",'\}');
    textValue = replace(textValue,"&",'\&');
    textValue = replace(textValue,"%",'\%');
    textValue = replace(textValue,"$",'\$');
    textValue = replace(textValue,"#",'\#');
    textValue = replace(textValue,"_",'\_');
    textValue = replace(textValue,"~",'\textasciitilde{}');
    textValue = replace(textValue,"^",'\textasciicircum{}');
    textValue = replace(textValue,"LATEXBACKSLASHPLACEHOLDER",'\textbackslash{}');
    textValue = replace(textValue,"<",'$<$');
    textValue = replace(textValue,">",'$>$');
end

function T = localBuildAnalysisTable(matlabData, campaignIds)
%LOCALBUILDANALYSISTABLE Assemble aligned errors for the requested campaigns.
%
%   T = localBuildAnalysisTable(matlabData, campaignIds) uses the original
%   errors saved after Section 2.1. Configuration order is Monopoles-UC,
%   Monopoles-SC, FSLWA-UC, and FSLWA-SC. Algorithm order is SVR, Wk-NN,
%   NNet, and GRP, matching the optimizer calls in the main script.
%
%   referenceTest must contain [x, y, z, campaignId] in the same row order
%   for all four configurations. Each original test row receives a unique
%   sampleID; positionID identifies coordinates rounded to six decimals.
%   Timing repetitions are not treated as additional statistical samples.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    TYPE_LABELS = ["Monopoles-UC", "Monopoles-SC", "FSLWA-UC", "FSLWA-SC"];
    antennaNames = ["Monopoles", "Monopoles", "FSLWA", "FSLWA"];
    channelNames = ["UC", "SC", "UC", "SC"];
    ALGORITHM_LABELS = ["SVR", "Wk-NN", "NNet", "GRP"];
    blocks = cell(16, 1);

    for typeIdx = 1:4
        for algorithmIdx = 1:4

            references   = matlabData.dataSets{typeIdx}.referenceTest;
            selectedRows = find(ismember(references(:, 4), campaignIds));
            inputData    = matlabData.dataSets{typeIdx}.inputTest(selectedRows,:);
            outputData   = matlabData.dataSets{typeIdx}.outputTest(selectedRows,:);
            estimations  = matlabData.models.type(typeIdx).algorithm(algorithmIdx).model(inputData);
            errorStr        = computePositioningError(estimations,outputData);
            [~, ~, positionNumber] = unique(round(references(:, 1:3), 6), 'rows');
            nSamples = numel(selectedRows);

            sampleID      = categorical(selectedRows);
            positionID    = categorical(positionNumber(selectedRows));
            campaignID    = categorical(references(selectedRows, 4));
            algorithm     = categorical(repmat(ALGORITHM_LABELS(algorithmIdx), nSamples, 1));
            antenna       = categorical(repmat(antennaNames(typeIdx), nSamples, 1));
            channelMode   = categorical(repmat(channelNames(typeIdx), nSamples, 1));
            configuration = repmat(TYPE_LABELS(typeIdx), nSamples, 1);
            x = references(selectedRows, 1);
            y = references(selectedRows, 2);
            z = references(selectedRows, 3);
            blocks{(typeIdx - 1) * 4 + algorithmIdx} = table( ...
                sampleID, positionID, campaignID, algorithm, antenna, channelMode, ...
                configuration, x, y, z, errorStr.error2D, 'VariableNames', ...
                {'sampleID', 'positionID', 'campaignID', 'algorithm', 'antenna', ...
                 'channelMode', 'configuration', 'x', 'y', 'z', 'error'});
        end
    end

    T = vertcat(blocks{:});
    T.algorithm = reordercats(T.algorithm, cellstr(ALGORITHM_LABELS));
    T.antenna = reordercats(T.antenna, {'Monopoles', 'FSLWA'});
    T.channelMode = reordercats(T.channelMode, {'UC', 'SC'});

    keyVariables = {'sampleID', 'positionID', 'campaignID', 'algorithm', 'configuration'};
    if height(unique(T(:, keyVariables))) ~= height(T)
        error('MAIN:DuplicateStatisticalKeys', ...
            'The statistical table contains duplicate sample/configuration/algorithm keys.');
    end
end

function result = localEvaluateConfigurationContrast(model, H, configuration, label, computeReduction)
%LOCALEVALUATECONFIGURATIONCONTRAST Estimate one contrast from a fitted LME.
%
%   H follows the coefficient order returned by designMatrix(model,'Fixed').
%   The one-degree-of-freedom F-test and its Satterthwaite denominator degrees
%   of freedom provide the corresponding two-sided t-Wald test and interval.
%   Percent reduction is 100*(1 - 1/R); it is not defined for the interaction.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    beta = fixedEffects(model);
    logRatio = H * beta;
    contrastVariance = H * model.CoefficientCovariance * H.';
    if ~isfinite(contrastVariance) || contrastVariance < -1e-12
        error('MAIN:InvalidContrastVariance', 'The estimated contrast variance is invalid.');
    end
    standardError = sqrt(max(contrastVariance, 0));
    [rawP, ~, numeratorDF, DF] = coefTest(model, H, 0, 'DFMethod', 'satterthwaite');
    if numeratorDF ~= 1 || isnan(DF) || DF <= 0 || ~isfinite(rawP)
        error('MAIN:InvalidContrastInference', ...
            'The planned contrast did not produce a valid one-degree-of-freedom test.');
    end

    criticalValue = tinv(0.975, DF);
    logLower = logRatio - criticalValue * standardError;
    logUpper = logRatio + criticalValue * standardError;
    ratio = exp(logRatio);
    ratioLower = exp(logLower);
    ratioUpper = exp(logUpper);

    reductionPercent = NaN;
    reductionLower = NaN;
    reductionUpper = NaN;
    if computeReduction
        reductionPercent = 100 * (1 - 1 / ratio);
        reductionLower = 100 * (1 - 1 / ratioLower);
        reductionUpper = 100 * (1 - 1 / ratioUpper);
    end

    holmP = NaN;
    result = table(configuration, label, logRatio, standardError, DF, ...
        ratio, ratioLower, ratioUpper, reductionPercent, reductionLower, ...
        reductionUpper, rawP, holmP);
end

function adjustedP = localHolmAdjustedP(rawP)
%LOCALHOLMADJUSTEDP Apply the Holm step-down correction to one test family.
%
%   adjustedP preserves the original order and shape of the input p-values.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    validateattributes(rawP, {'numeric'}, ...
        {'vector', 'real', 'finite', '>=', 0, '<=', 1}, mfilename, 'rawP');
    [sortedP, order] = sort(rawP(:));
    nTests = numel(sortedP);
    sortedAdjusted = min(1, cummax((nTests:-1:1).' .* sortedP));
    adjustedP = zeros(size(rawP));
    adjustedP(order) = sortedAdjusted;
end

function textValues = localFormatStatisticalP(pValues)
%LOCALFORMATSTATISTICALP Format p-values without displaying rounded zeroes.
%
%   Missing p-values are represented by a dash; p < 0.001 is shown explicitly.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22/06/2026

    textValues = repmat("-", size(pValues));
    finiteRows = isfinite(pValues);
    textValues(finiteRows) = compose('%.3f', pValues(finiteRows));
    textValues(finiteRows & pValues < 0.001) = "< 0.001";
end

function isAvailable = localSingleChannelResultsAvailable(matlabData, nConfigurations, algorithmIds)
%LOCALSINGLECHANNELRESULTSAVAILABLE Check if the single-channel results are stored in matlabData.
%
%   isAvailable = localSingleChannelResultsAvailable(matlabData, nConfigurations, algorithmIds)
%   returns true only if matlabData.singleChannelAnalysis contains the errors of every
%   configuration (1..nConfigurations) for every algorithm in algorithmIds. Incomplete results
%   (for instance, from an interrupted run) are reported as not available.

    isAvailable = isfield(matlabData,'singleChannelAnalysis') && ...
        isstruct(matlabData.singleChannelAnalysis) && ...
        isfield(matlabData.singleChannelAnalysis,'models') && ...
        isfield(matlabData.singleChannelAnalysis.models,'type');
    if ~isAvailable
        return
    end

    typeResults = matlabData.singleChannelAnalysis.models.type;
    isAvailable = isfield(typeResults,'algorithm') && numel(typeResults) >= nConfigurations;
    if ~isAvailable
        return
    end

    for typeId = 1:nConfigurations
        algorithmResults = typeResults(typeId).algorithm;
        for algorithmIdx = algorithmIds
            isAvailable = isAvailable && numel(algorithmResults) >= algorithmIdx && ...
                isstruct(algorithmResults(algorithmIdx).error) && ...
                isfield(algorithmResults(algorithmIdx).error,'error2D') && ...
                ~isempty(algorithmResults(algorithmIdx).error.error2D);
        end
    end
end
