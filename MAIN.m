% =========================================================================================================
% COLAB UPCT
% =========================================================================================================
%{

BLE Positioning Solutions via Separate-Channel Fingerprinting and Frequency Scanned Antennas

Data source:

The data used by this script can be downloaded from the zenodo repository: https://zenodo.org/records/14548531
Bluetooth Low Energy Separate Channel Fingerprinting dataset with Frequency-Scanned Antennas and Monopole

External code:

This code is divided into the following sections:
    - 1: Load raw data 
    - 2: Trained positioning models
    - 3: Analyze effect between hardware and fingerprinting strategy
    - 4: Analysis for each campaign individually
    - 5: Presence of obstacles

Authors:
    - Fernando J. Aranda (UEx)
    - José A.López Pastor
    - Antonio Hernández Mateos
    - Jose Luis Gómez Tornero
    - Fernando J. Álvarez (UEx)

 Date: 25/03/2026
%}
clear all
close all
clc
warning off
addpath("C:\Users\34664\Main\Matlab");

flags.section = [true false false false false true true];
pltUtils = getPlotUtils();

% Increase all plot font sizes by 4 units
pltUtils.ticsSize   = pltUtils.ticsSize   + 4;
pltUtils.labelSize  = pltUtils.labelSize  + 4;
pltUtils.legendSize = pltUtils.legendSize + 4;

% ============================================================================================================
% Section 1: Load raw data
% ============================================================================================================
%{
    Data bases from its raw format are loaded and transformed into the
    standard matrix notation used for fingerprinting positioning.

    Here this transformation is done twice, first without considering
    channel information (Unified Channel) and secondly separating between
    the availables frequencies (Channel Separation Fingerprinting).

%}
load("C:\Users\34664\Main\DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_LWA.mat","db");
dbFlwa      =  db;
load("C:\Users\34664\Main\DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_Monopoles.mat","db");
dbMonopoles = db;

% Create fingerprinting matrices
flags.applySimpleStructure = false;

% Unified channel (UC)
flwaUc      = getFingerprintingMatricesFromStaticPositioningDb(dbFlwa,flags);
monopolesUc = getFingerprintingMatricesFromStaticPositioningDb(dbMonopoles,flags);
% Channel Separation (CS)
flags.separateFrequencies = true;
flwaSc      = getFingerprintingMatricesFromStaticPositioningDb(dbFlwa,flags);
monopolesSc = getFingerprintingMatricesFromStaticPositioningDb(dbMonopoles,flags);
models      = struct;% Section 5: RSS distribution analysis No channel info

% ===========================================================================================================
% Section  2: Model training 
% ============================================================================================================
%{
    For each algorithm and combination (hardware + fingerprinting type) a
    model is optimized using the training day and test data from day 1.
    The corresponding models will be used in the following sections. 

%}
if (flags.section(2))

    try
        for typeId = 1:1:4
        
            switch typeId   
                case 1
                    db = monopolesUc;
                case 2
                    db = monopolesSc;
                case 3
                    db = flwaUc;
                case 4
                    db = flwaSc;
            end
        
            % Prepare matrices
            inputTraining  = db.target(1).dbType(1).featureMatrix;
            inputTest      = db.target(1).dbType(3).featureMatrix;
            outputTraining = db.target(1).dbType(1).referenceMatrix;
            outputTest     = db.target(1).dbType(3).referenceMatrix;
        
            % Filter only the first campaing
            flags.camapaignsIds = [1];
            bool = ismember(outputTest(:,6),flags.camapaignsIds);
            inputTest = inputTest(bool,:);
            outputTest = outputTest(bool,:);
        
            % Only coordinates
            outputTraining = outputTraining(:, 1:3);
            outputTest     = outputTest(:, 1:3);
        
            % Comparison
            flags.measureComputationalTime = false;
            flags.completeSearch           = false;
            flags.reducedSearch            = true;
            flags.allowXYZvariability      = false;
            flags.maxTime                  = 10;
            flags.trainingTime             = flags.maxTime;
            flags.kFolds                   = 5;
            flags.kfold                    = flags.kFolds;
            flags.verbose                  = 0;
            flags.acquisitionFunctionName  = 'expected-improvement-plus';
            
            [~, ~,  modelSvm, paramsSvm,  ~] = optimizeSvmFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
            [~, ~, modelWkNN, paramsWkNN, ~] = optimizeWknnFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
            [~, ~, modelNNet, paramsNNet, ~] = optimizeNeuralNetworkFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags); 
            [~, ~,  modelGpr, paramsGpr,  ~] = optimizeGaussianProcessFingerprintingPositioning(inputTraining, inputTest, outputTraining, outputTest, flags);
        
            models.type(typeId).modelSvm  = modelSvm;
            models.type(typeId).modelWkNN = modelWkNN;
            models.type(typeId).modelNNet = modelNNet;
            models.type(typeId).modelGpr  = modelGpr;

            models.type(typeId).paramsSvm  = paramsSvm;
            models.type(typeId).paramsWkNN = paramsWkNN;
            models.type(typeId).paramsNNet = paramsNNet;
            models.type(typeId).paramsGpr  = paramsGpr;
    
        end 

    catch ERROR
        showErrorMessage(ERROR);
    end
end
% ============================================================================================================

% ===========================================================================================================
% Section  3: Strategy optimization
% ============================================================================================================
%{
    With the models trained in the previous section the best overall
    strategy is optimized. The options are:
        - Monopoles UC
        - Monopoles SC
        - FLWA UC
        - FLWA SC
    Accuracy/Error is analyze using all testing days without furniture.
%}
% ============================================================================================================
if (flags.section(3))
    try
        resultsAvg    = [];
        resultsStd = [];
        resultsRaw = [];
        errorStruct = struct;
        for typeId = 1:1:4
        
            switch typeId   
                case 1
                    db = monopolesUc;
                case 2
                    db = monopolesSc;
                case 3
                    db = flwaUc;
                case 4
                    db = flwaSc;
            end
        
            % Prepare matrices (models are already trained, so only test data)
            inputTest      = db.target(1).dbType(3).featureMatrix;
            outputTest     = db.target(1).dbType(3).referenceMatrix;
        
            % Filter only canpaigns without furniture
            flags.camapaignsIds = [1 8 15 22 29 51 86 94];
            bool       = ismember(outputTest(:,6),flags.camapaignsIds);
            inputTest  = inputTest(bool,:);
            outputTest = outputTest(bool,:);
        
            % Only coordinates
            outputTest  = outputTest(:, 1:3);
        
            % Estimations and error
            estimations = models.type(typeId).modelSvm(inputTest);
            errorSvm     = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelWkNN(inputTest);
            errorWkNN   = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelNNet(inputTest);
            errorNNet   = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelGpr(inputTest);
            errorGpr    = computePositioningError(estimations, outputTest); 

            errorStruct.type(typeId).errorSvm   = errorSvm;
            errorStruct.type(typeId).errorWkNN = errorWkNN;
            errorStruct.type(typeId).errorGpr  = errorGpr;
            errorStruct.type(typeId).errorNNet = errorNNet;
   
            % Results array
            %resultsRaw = [resultsRaw; errorSvm.error3D errorWkNN.error3D errorNNet.error3D errorGpr.error3D];
            resultsAvg = [resultsAvg; errorSvm.m3dErr errorWkNN.m3dErr errorNNet.m3dErr errorGpr.m3dErr];
            resultsStd = [resultsStd; errorSvm.m3dStd  errorWkNN.m3dStd  errorNNet.m3dStd  errorGpr.m3dStd];
        
        end 

        % ========================================================================================================================
        % Table: Comparative results
        dt.rowNames            = ["SVM";"Wk-NN";"NNet";"GPR"];
        dt.columnNames         = ["Algorithm", "Monopoles UC", "Monopoles SC", "FLWA UC", "FLWA SC"];
        dt.valuesFormat        = ["%.2f","%.2f","%.2f","%.2f","%.2f"];
        dt.dataMatrix          = resultsAvg';  
        dt.stdMatrix           = resultsStd';  
        dt.outputPath          = strcat("results\comparativeTable.tex");                        
        dt.tableCaption        = strcat("Performance for each hardware considering both UCF and SCF and the four tested algorithms.");  
        dt.tableLabel          = strcat("comparativeTable");
        dt.fontSize = 2;
        matlabTableToLatexTable(dt);
        % ========================================================================================================================

        % ========================================================================================================================
        % Statistical analysis

        % Friedman test: significant differences between hardware+fingerpritning type
        [p_friedman, tbl, stats] = friedman(resultsAvg', 1, 'off');
        disp(strcat(" Friedmantest p-val: ",num2str(p_friedman)));

        % Friedman test: significant differences between fingerprintingalgorithms
        [p_friedman, tbl, stats] = friedman(resultsAvg, 1, 'off');
        disp(strcat(" Friedmantest p-val: ",num2str(p_friedman)));

        % Pairwise p-vals methods/algorithms
        p_MonopolesUc = signrank(resultsAvg(end,:)',resultsAvg(1,:)', 'tail', 'right');
        p_MonopolesSc = signrank(resultsAvg(end,:)',resultsAvg(2,:)', 'tail', 'right');
        p_FlwaUc = signrank(resultsAvg(end,:)',resultsAvg(3,:)', 'tail', 'right');
        pvalues = [p_MonopolesUc, p_MonopolesSc, p_FlwaUc];
        [corrected_p, corrected_h] = bonf_holm(pvalues,0.1);

        % Signrank test between error distributions
        pVal = [];
        hVal = [];
        for typeId = 1:1:3
            [p_Svm,h_Svm,stats] = signrank(errorStruct.type(typeId).errorSvm.error2D,     errorStruct.type(4).errorSvm.error2D,   'tail', 'right');
            [p_WkNN,h_WkNN,stats] = signrank(errorStruct.type(typeId).errorWkNN.error2D, errorStruct.type(4).errorWkNN.error2D, 'tail', 'right');
            [p_Gpr,h_Gpr,stats] = signrank(errorStruct.type(typeId).errorGpr.error2D,   errorStruct.type(4).errorGpr.error2D,  'tail', 'right');
            [p_NNet,h_NNet,stats] = signrank(errorStruct.type(typeId).errorNNet.error2D, errorStruct.type(4).errorNNet.error2D, 'tail', 'right');
            pVal = [pVal; p_Svm p_WkNN p_NNet p_Gpr];
            hVal = [hVal; h_Svm h_WkNN h_NNet h_Gpr];
        end

        % Table: Comparative results
        dt =  struct;
        dt.rowNames            = ["SVM";"Wk-NN";"NNet";"GPR"];
        dt.columnNames         = ["Algorithm", "Monopoles UC", "Monopoles SC", "FLWA UC"];
        dt.valuesFormat        = ["%.2f","%.2f","%.2f","%.2f"];
        dt.dataMatrix          = pVal';  
        dt.outputPath          = strcat("results\comparativeTable_pVals.tex");                        
        dt.tableCaption        = strcat("P-values after comparing each method with the FLWA-SC using the Wilcoxon signed test.");  
        dt.tableLabel          = strcat("comparativeTable_pVal");
        dt.fontSize = 2;
        matlabTableToLatexTable(dt);
      
        % ========================================================================================================================
        % Figure:   CDF Plots Wk-NN
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        h(1) = cdfplot(errorStruct.type(1).errorWkNN.error3D);
        h(1).Color = pltUtils.advancePalette(1,:);
        h(1).LineWidth = 4;
        hold on
        h(2) = cdfplot(errorStruct.type(2).errorWkNN.error3D);
        h(2).Color = pltUtils.advancePalette(2,:);
        h(2).LineWidth = 4;
        hold on
        h(3) = cdfplot(errorStruct.type(3).errorWkNN.error3D);
        h(3).Color = pltUtils.advancePalette(3,:);
        h(3).LineWidth = 4;
        hold on
        h(4) = cdfplot(errorStruct.type(4).errorWkNN.error3D);
        h(4).Color = pltUtils.advancePalette(4,:);
        h(4).LineWidth = 4;
        hold on
        set(gca, 'FontSize', pltUtils.ticsSize) 
        title("")
        ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
        Lgnd.NumColumns = 4;
        print(fig,strcat("results/cdf_WKNN",'.pdf'),'-dpdf');
        % =========================================================================================================================

        % ========================================================================================================================
        % Figure:   CDF Plots SVM
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        h(1) = cdfplot(errorStruct.type(1).errorSvm.error3D);
        h(1).Color = pltUtils.advancePalette(1,:);
        h(1).LineWidth = 4;
        hold on
        h(2) = cdfplot(errorStruct.type(2).errorSvm.error3D);
        h(2).Color = pltUtils.advancePalette(2,:);
        h(2).LineWidth = 4;
        hold on
        h(3) =cdfplot(errorStruct.type(3).errorSvm.error3D);
        h(3).Color = pltUtils.advancePalette(3,:);
        h(3).LineWidth = 4;
        hold on
        h(4) = cdfplot(errorStruct.type(4).errorSvm.error3D);
        h(4).Color = pltUtils.advancePalette(4,:);
        h(4).LineWidth = 4;
        hold on
        set(gca, 'FontSize', pltUtils.ticsSize) 
        title("")
        ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
        Lgnd.NumColumns = 4;
        print(fig,strcat("results/cdf_SVM",'.pdf'),'-dpdf');
        % =========================================================================================================================

        % ========================================================================================================================
        % Figure:   CDF Plots errorGpr
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        h(1) = cdfplot(errorStruct.type(1).errorGpr.error3D);
        h(1).Color = pltUtils.advancePalette(1,:);
        h(1).LineWidth = 4;
        hold on
        h(2) = cdfplot(errorStruct.type(2).errorGpr.error3D);
        h(2).Color = pltUtils.advancePalette(2,:);
        h(2).LineWidth = 4;
        hold on
        h(3) =cdfplot(errorStruct.type(3).errorGpr.error3D);
        h(3).Color = pltUtils.advancePalette(3,:);
        h(3).LineWidth = 4;
        hold on
        h(4) = cdfplot(errorStruct.type(4).errorGpr.error3D);
        h(4).Color = pltUtils.advancePalette(4,:);
        h(4).LineWidth = 4;
        hold on
        set(gca, 'FontSize', pltUtils.ticsSize) 
        title("")
        ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
        Lgnd.NumColumns = 4;
        print(fig,strcat("results/cdf_GPR",'.pdf'),'-dpdf');
        % =========================================================================================================================

        % ========================================================================================================================
        % Figure:   CDF Plots errorGpr
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        h(1) = cdfplot(errorStruct.type(1).errorNNet.error3D);
        h(1).Color = pltUtils.advancePalette(1,:);
        h(1).LineWidth = 4;
        hold on
        h(2) = cdfplot(errorStruct.type(2).errorNNet.error3D);
        h(2).Color = pltUtils.advancePalette(2,:);
        h(2).LineWidth = 4;
        hold on
        h(3) = cdfplot(errorStruct.type(3).errorNNet.error3D);
        h(3).Color = pltUtils.advancePalette(3,:);
        h(3).LineWidth = 4;
        hold on
        h(4) = cdfplot(errorStruct.type(4).errorNNet.error3D);
        h(4).Color = pltUtils.advancePalette(4,:);
        h(4).LineWidth = 4;
        hold on
        set(gca, 'FontSize', pltUtils.ticsSize) 
        title("")
        ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
        Lgnd.NumColumns = 4;
        print(fig,strcat("results/cdf_NNet",'.pdf'),'-dpdf');
        % =========================================================================================================================
        
        % ========================================================================================================================
        % Figure:   CDF Plots FLWA for all algorithms
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        h(1) = cdfplot(errorStruct.type(4).errorSvm.error3D);
        h(1).Color = pltUtils.advancePalette(1,:);
        h(1).LineWidth = 4;
        hold on
        h(2) = cdfplot(errorStruct.type(4).errorWkNN.error3D);
        h(2).Color = pltUtils.advancePalette(2,:);
        h(2).LineWidth = 4;
        hold on
        h(3) = cdfplot(errorStruct.type(4).errorGpr.error3D);
        h(3).Color = pltUtils.advancePalette(3,:);
        h(3).LineWidth = 4;
        hold on
        h(4) = cdfplot(errorStruct.type(4).errorNNet.error3D);
        h(4).Color = pltUtils.advancePalette(4,:);
        h(4).LineWidth = 4;
        hold on
        set(gca, 'FontSize', pltUtils.ticsSize) 
        title("")
        ylabel("CDF",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        xlabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
        Lgnd = legend('SVM','W$k$-NN','GPR','MLP','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize,'Interpreter','latex');
        Lgnd.NumColumns = 4;
        print(fig,strcat("results/cdf_flwa",'.pdf'),'-dpdf');
        % =========================================================================================================================
        
    catch ERROR
        showErrorMessage(ERROR);
    end
end
% ============================================================================================================

% ===========================================================================================================
% Section  4: Error for each campaign individually
% ============================================================================================================
%{
     The trained models are applyed for each campaign individually.
%}
% ============================================================================================================
if (flags.section(4))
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
                    db = flwaUc;
                case 4
                    db = flwaSc;
            end
        
            % Prepare matrices
            inputTraining  = db.target(1).dbType(1).featureMatrix;
            inputTest      = db.target(1).dbType(3).featureMatrix;
            outputTraining = db.target(1).dbType(1).referenceMatrix;
            outputTest     = db.target(1).dbType(3).referenceMatrix;
        
            % Filter only Campaigns without furniture (1 2 3 5 7 9 11 12)
            bool       = ismember(outputTest(:,6),campaignId);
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
            estimations = models.type(typeId).modelSvm(inputTest);
            errorSvm   = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelWkNN(inputTest);
            errorWkNN = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelNNet(inputTest);
            errorNNet = computePositioningError(estimations, outputTest); 
            estimations = models.type(typeId).modelGpr(inputTest);
            errorGpr  = computePositioningError(estimations, outputTest); 
    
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
    catch ERROR
        showErrorMessage(ERROR);
    end
end

% ============================================================================================================================
% Section  4: Error for each campaign individually
% ============================================================================================================================
%{
     The trained models are applyed for each campaign individually.
%}
% ============================================================================================================================
if (flags.section(5))

    pltUtils = getPlotUtils();

    % Increase all plot font sizes by 4 units
    pltUtils.ticsSize   = pltUtils.ticsSize   + 4;
    pltUtils.labelSize  = pltUtils.labelSize  + 4;
    pltUtils.legendSize = pltUtils.legendSize + 4;

    % ========================================================================================================================
    % Figure: Days without furniture, all options SVM
    idx  = [1:1:7];  
    days = [1 8 15 22 29 51 86 ];
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

    plot(days,resultsMonopolesUc(idx,1)','-*','Color',pltUtils.advancePalette(1,:));
    hold on
    plot(days,resultsMonopolesSc(idx,1)','-*','Color',pltUtils.advancePalette(2,:));
    hold on
    plot(days,resultsFlwaUc(idx,1)','-*','Color',pltUtils.advancePalette(3,:));
    hold on
    plot(days,resultsFlwaSc(idx,1)','-*','Color',pltUtils.advancePalette(4,:));
    hold on
    set(gca, 'FontSize', 22) 
    xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/timeEvolution_SVM",'.pdf'),'-dpdf');
    % ========================================================================================================================

    % ========================================================================================================================
    % Summary table
    MonopolesUcRelativeIncrease = 100*(resultsMonopolesUc(idx(end),2)-resultsMonopolesUc(idx(1),2))/resultsMonopolesUc(idx(1),2);
    MonopolesScRelativeIncrease = 100*(resultsMonopolesSc(idx(end),2)-resultsMonopolesSc(idx(1),2))/resultsMonopolesSc(idx(1),2);
    FlwaUcRelativeIncrease      = 100*(resultsFlwaUc(idx(end),2)-resultsFlwaUc(idx(1),2))/resultsFlwaUc(idx(1),2);
    FlwaScRelativeIncrease      = 100*(resultsFlwaSc(idx(end),2)-resultsFlwaSc(idx(1),2))/resultsFlwaSc(idx(1),2);
   
    MonopolesUc_p = polyfit(days, resultsMonopolesUc(idx,2), 1);
    MonopolesSc_p = polyfit(days, resultsMonopolesSc(idx,2), 1);
    FlwaUc_p      = polyfit(days, resultsFlwaUc(idx,2), 1);
    FlwaSc_p      = polyfit(days, resultsFlwaSc(idx,2), 1);

    data = [...
        resultsMonopolesUc(idx(1),2) resultsMonopolesUc(idx(end),2) MonopolesUcRelativeIncrease MonopolesUc_p(1); ...
        resultsMonopolesSc(idx(1),2) resultsMonopolesSc(idx(end),2) MonopolesScRelativeIncrease MonopolesSc_p(1); ...
        resultsFlwaUc(idx(1),2) resultsFlwaUc(idx(end),2) FlwaUcRelativeIncrease FlwaUc_p(1); ...
        resultsFlwaSc(idx(1),2) resultsFlwaSc(idx(end),2) FlwaScRelativeIncrease FlwaSc_p(1)];

    % Table: Comparative results
    dt.rowNames            = ["Monopoles UC"; "Monopoles SC"; "FLWA UC";"FLWA SC"];
    dt.columnNames         = ["Configuration", "Error day 1", "Error day 94", "Increase", "Slope (m/day)" ];                                                
    dt.valuesFormat        = ["%.2f","%.2f","%.2f","%.2f"];
    dt.dataMatrix          = data;  
    dt.outputPath          = strcat("results\timeEvolution.tex");                        
    dt.tableCaption        = strcat("");  
    dt.tableLabel          = strcat("timeEvolution");
    dt.fontSize = 2;
    matlabTableToLatexTable(dt);
   
    % ========================================================================================================================

    % ========================================================================================================================
    % Figure: Days without furniture, all options Wk-NN
    idx  = [1:1:7];  
    days = [1 8 15 22 29 51 86];
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

    plot(days,resultsMonopolesUc(idx,2)','-*','Color',pltUtils.advancePalette(1,:));
    hold on
    plot(days,resultsMonopolesSc(idx,2)','-*','Color',pltUtils.advancePalette(2,:));
    hold on
    plot(days,resultsFlwaUc(idx,2)','-*','Color',pltUtils.advancePalette(3,:));
    hold on
    plot(days,resultsFlwaSc(idx,2)','-*','Color',pltUtils.advancePalette(4,:));
    hold on
    set(gca, 'FontSize', pltUtils.ticsSize) 
    xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/timeEvolution_WkNN",'.pdf'),'-dpdf');
    % =========================================================================================================================

    % ========================================================================================================================
    % Figure: Days without furniture, all options NNet
    idx  = [1:1:7];  
    days = [1 8 15 22 29 51 86 ];
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

    plot(days,resultsMonopolesUc(idx,3)','-*','Color',pltUtils.advancePalette(1,:));
    hold on
    plot(days,resultsMonopolesSc(idx,3)','-*','Color',pltUtils.advancePalette(2,:));
    hold on
    plot(days,resultsFlwaUc(idx,3)','-*','Color',pltUtils.advancePalette(3,:));
    hold on
    plot(days,resultsFlwaSc(idx,3)','-*','Color',pltUtils.advancePalette(4,:));
    hold on
    set(gca, 'FontSize', pltUtils.ticsSize) 
    xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/timeEvolution_NNet",'.pdf'),'-dpdf');
    % =========================================================================================================================

    % ========================================================================================================================
    % Figure: Days without furniture, all options GPR
    idx  = [1:1:7];  
    days = [1 8 15 22 29 51 86 ];
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

    plot(days,resultsMonopolesUc(idx,4)','-*','Color',pltUtils.advancePalette(1,:));
    hold on
    plot(days,resultsMonopolesSc(idx,4)','-*','Color',pltUtils.advancePalette(2,:));
    hold on
    plot(days,resultsFlwaUc(idx,4)','-*','Color',pltUtils.advancePalette(3,:));
    hold on
    plot(days,resultsFlwaSc(idx,4),'-*','Color',pltUtils.advancePalette(4,:));
    hold on
    set(gca, 'FontSize', pltUtils.ticsSize) 
    xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('Monopole UC','Monopole SP','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/timeEvolution_GPR",'.pdf'),'-dpdf');
    % =========================================================================================================================

    % ========================================================================================================================
    % Figure: Analysis of obstacles
    idxFur    = [9 10 11 12];
    idxNoFur  = [3 4 5 7 ]; 
    days      = [15 22 29 52];
    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

    plot(days,resultsMonopolesUc(idxNoFur,2),'-*','Color',pltUtils.advancePalette(1,:));
    hold on
    plot(days,resultsMonopolesSc(idxFur,2)','-*','Color',pltUtils.advancePalette(2,:));
    set(gca, 'FontSize', pltUtils.ticsSize) 
    xlabel("Days",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    ylabel("Error (m)",'FontSize',pltUtils.labelSize,'FontName', 'Times New Roman','Interpreter','none');
    Lgnd = legend('No obstacles','Obstacles','FLWA UC','FLWA SC','Location','NorthOutside','FontName', 'Times New Roman','FontSize',pltUtils.legendSize);
    Lgnd.NumColumns = 4;
    print(fig,strcat("results/Analysis_obstacles",'.pdf'),'-dpdf');
    % =========================================================================================================================
end

% ===========================================================================================================
% Section  6: Heatmaps
% ============================================================================================================
if (flags.section(6))
    for typeId = 1:1:4
    
        switch typeId   
            case 1
                db = monopolesUc;
                plotName = "monopolesUc";
            case 2
                db = monopolesSc;
                plotName = "monopolesSc";
            case 3
                db = flwaUc;
                plotName = "flwaUc";
            case 4
                db = flwaSc;
                plotName = "flwaSc";
        end
    
        % Prepare matrices
        inputTraining  = db.target(1).dbType(1).featureMatrix;
        outputTraining = db.target(1).dbType(1).referenceMatrix;
    
        heatmaps = plotRSSHeatmapsGrid(plotName,inputTraining, outputTraining(:,1:2), 0.5);
    end
end
% ===========================================================================================================
% Section  7: Adaptative thresholding
% ============================================================================================================





% ==========================================================================================================
% ==========================================================================================================
% AUX FUNCTIONS
% =========================================================================================================
% ==========================================================================================================
function heatmaps = plotRSSHeatmapsGrid(plotName,RSS, coords, gridStep, interpMethod)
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

        % -------------------------------
        % Plot heatmap
        % -------------------------------
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
        imagesc(xCenters, yCenters, Zfinal);
        set(gca, 'YDir', 'normal');
        axis equal tight;
        colorbar;
        colormap turbo;

        xlabel('x');
        ylabel('y');
        title(sprintf('RSS Heatmap - Transmitter %d', tx));

        hold on;
        scatter(x(valid), y(valid), 25, rssValid, 'filled','MarkerEdgeColor', 'k');
        hold off;

        print(fig,strcat("results/Heatmaps/",strcat(plotName,"_","Antenna_",num2str(tx)),'.pdf'),'-dpdf');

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