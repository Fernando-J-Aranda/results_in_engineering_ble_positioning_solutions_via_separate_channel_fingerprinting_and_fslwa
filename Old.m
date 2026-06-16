%{
    PART_1: 
        - Análisis Standard de los métodos fingerprinting sobre cada BD.
    PART_2:
        - RSS Heatmaps para evaluar la directividad de las FSLWA frente a los monopolos.
    PART_3: 
        -Optimization of Channel-Separation strategies for FSLWA.
%}
    clear all
    close all
    warning off
    clc
    addpath("Matlab\","Matlab\create_databases\","Matlab\indoor_positioning\","Matlab\indoor_positioning\","Matlab\math\","Matlab\PhD","Matlab\utils")

    flags.repeatSection = [false false false true];
    plotUtils = getPlotUtils();
    defs      = getConstants();

    outputFolder  = "0_PROJECTS/2025_IEEE_Sensors_COLAB_UPCT_UEx/results/";
    projectName   = "COLAB_UPCT_UEx";

    %% Databases to load
    folderWithDb = [
        "DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_Monopoles.mat";                ...
        "DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_LWA.mat"];
    
    for folderId = 1:1:size(folderWithDb,1)
        copyfile(strcat(folderWithDb(folderId)),"0_PROJECTS\2025_IEEE_Sensors_COLAB_UPCT_UEx\Databases");
    end

    optimizationOptions                          = struct;
    optimizationOptions.repeatAll                = 1;
    optimizationOptions.acquisitionFunctionName  = 'expected-improvement-plus';
    optimizationOptions.verbose                  = 0;
    optimizationOptions.showPlots                = false;
    optimizationOptions.measureComputationalTime = true;
    optimizationOptions.maxTime                  = 1;
    optimizationOptions.allowXYZvariability      = false;
    optimizationOptions.completeSearch           = false;
    optimizationOptions.rssRepresentationOption  = false;
    optimizationOptions.showLog                  = true;

    %% PART 1 - STANDARD FINGERPRINTING OPTIMIZATION
    %{
       - Análisis standard de todos los algoritmos básicos fingerprinting
       sobre las dos bases de datos por separado. NO SE CONSIDERA CHANNEL-SEPARATION. 

       - Aquí se estaría buscando el mejor método para cada base de datos
       por separado.
    %}
    if (flags.repeatSection(1))
        optimizationOptions.algorithmsFamilyNames = defs.fingerprintingAlgorithmsESWA.list;
        databasesPaht   = "0_PROJECTS\2025_IEEE_Sensors_COLAB_UPCT_UEx\Databases";
        resultsPath     = "0_PROJECTS\2025_IEEE_Sensors_COLAB_UPCT_UEx\results\";
        [resultsStruct] = completeFingerprintingAlgorithmAnalysis(databasesPaht,optimizationOptions,resultsPath);
        disp("-") % TODO ¿Qué hago con esto?
    end
    %% PART 2 - RSS HEATMAPS
    %{
       - Aquí se generan los heatmaps del entorno experimental para
       comparar las FSLWA frente a los monopolos.
    %}
    if (flags.repeatSection(2))
        for representationId = 1:1:1 
            for dbIdx = 1:2
            
                if (dbIdx == 1)
                    load("DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_LWA.mat"); 
                    dbName = "FSLWA";
                    receiversList = 1:1:4;
                else
                    load("DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_Monopoles.mat");
                    dbName = "Monopoles";
                    receiversList = 5:1:8;
                end
    
                switch representationId
                    case defs.rssRepresentation.normal 
                        db.data.rss_dBm = db.data.rss_dBm;
                        representationName = "";
                    case defs.rssRepresentation.positive  
                        db.data.rss_dBm = changeRssScaleToPositive(db.data.rss_dBm);
                        representationName = "_Positive";
                    case defs.rssRepresentation.zeroToOne
                        db.data.rss_dBm = changeRssScaleToZeroToOneNormalized(db.data.rss_dBm);
                        representationName = "_Normalized";
                    case defs.rssRepresentation.exponential
                        db.data.rss_dBm = changeRssScaleToExponential(db.data.rss_dBm,50);
                        representationName = "_Exponential";
                    case defs.rssRepresentation.powed
                        db.data.rss_dBm = changeRssScaleToPowed(db.data.rss_dBm,8);
                        representationName = "_Powed";
                end
            
                coordinatesX = unique(db.data.coordinates_m(:,1))';
                coordinatesY = unique(db.data.coordinates_m(:,2))';
                rssMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4);
                xCoordinates = zeros(length(coordinatesY),length(coordinatesX));
                yCoordinates = zeros(length(coordinatesY),length(coordinatesX));
                rssStdMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4);
                meanNstdMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4);
                transformationVectorY = 13:-1:1;
            
                for xIdx = 1:1:length(coordinatesX)
                    for yIdx = length(coordinatesY):-1:1
                        bool1 = boolean((db.data.coordinates_m(:,1) == coordinatesX(xIdx)).*(db.data.coordinates_m(:,2) == coordinatesY(yIdx)));
                        for chId = 37:1:39
                            bool2 = boolean(db.data.bleFrequencyChannelId == chId);
                            for recevierIdx = 1:1:length(receiversList)
                                bool3 = boolean(db.data.anchorId == receiversList(recevierIdx));
                                if (boolean(bool1.*bool2.*bool3) == 0)
                                    disp("-")
                                end
                                rssMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) = mean(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)));
                                rssStdMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) = std(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)));
                                meanNstdMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) = abs(mean(db.data.rss_dBm(boolean(bool1.*bool2.*bool3))))/std(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)));
                                
                            end
                        end
                        xCoordinates(transformationVectorY(yIdx),xIdx) = coordinatesX(xIdx);
                        yCoordinates(transformationVectorY(yIdx),xIdx) = coordinatesY(yIdx);
                    end
                end
            
                % FIGURES
                plotUtils = getPlotUtils();
        
                % Heatmaps for each antenna and all channels
                for recevierIdx = 1:4
        
                    subplotWidth = 0.28;
                    subplotHeight = 0.4;
                    positions = [ ...
                        0.05 0.07 subplotWidth subplotHeight; ...
                        0.35 0.07 subplotWidth subplotHeight; ...
                        0.65 0.07 subplotWidth subplotHeight; ...
                        0.05 0.5 subplotWidth subplotHeight; ...
                        0.35 0.5 subplotWidth subplotHeight; ...
                        0.65 0.5 subplotWidth subplotHeight];
                    labelFontSize = 14;
            
                    fig = figure('PaperUnits','centimeters','PaperSize',[29.7,21],'PaperPosition',[0 0 29.7 21],'visible','off'); 
                    for chId = 37:1:39
            
                        subplot('Position',positions((chId-36),:))
                        image(coordinatesX,fliplr(coordinatesY),rssMatrix(:,:,chId-36,recevierIdx),'CDataMapping','scaled')
                        %c = colorbar;
                        %c.Label.String = 'RSS (dBm)';
                        hold on
                        plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',30,'Color','k');
                        hold on
                        text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
                        
                        %ax = gca;
                        %ax.FontSize = plotUtils.bigFigure.ticsSize;
                        %xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %title(strcat("Mean RSS Channel - ",num2str(chId)),'FontSize',20)
        
                        xlabel("x (m)",'FontName','Times New Roman','FontSize',labelFontSize)
                        if (chId == 37)
                            ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                        else
                            set(gca, 'YTickLabel', []);
                        end
                        ax = gca;
                        ax.FontSize = labelFontSize-3;
        
                        if(chId == 39)
                            c = colorbar('Position', [0.935 0.07 0.02 subplotHeight]);
                            c.Label.String   = 'Mean RSS (dBm)';
                            c.FontSize       = labelFontSize-3;
                            c.Label.FontSize = labelFontSize;
                        end
        
                        subplot('Position',positions((chId-36)+3,:))
                        %disp((chId-36)*2)
                        image(coordinatesX,fliplr(coordinatesY),rssStdMatrix(:,:,chId-36,recevierIdx),'CDataMapping','scaled')
                        %c = colorbar;
                        %c.Label.String = 'RSS (dBm)';
                        hold on
                        plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',35,'Color','k');
                        hold on
                        %text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
                        %ax = gca;
                        %ax.FontSize = plotUtils.bigFigure.ticsSize;
                        %xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %title(strcat("Mean RSS Channel - ",num2str(chId)),'FontSize',20)
                        
                        set(gca, 'XTickLabel', []);
                        if (chId == 37)
                            ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                            ax = gca;
                            ax.FontSize = labelFontSize;
                        else
                            set(gca, 'YTickLabel', []);
                        end
        
                        title(strcat("Ch - ",num2str(chId)),'FontName','Times New Roman','FontSize',labelFontSize+4);
        
                        if(chId == 39)
                            c = colorbar('Position', [0.935 0.5 0.02 subplotHeight]);
                            c.Label.String   = 'Std RSS (dBm)';
                            c.FontSize       = labelFontSize-3;
                            c.Label.FontSize = labelFontSize;
                        end
                    end
                        sgtitle(strcat(dbName," - P",num2str(receiversList(recevierIdx))),'FontName','Times New Roman','FontSize',labelFontSize+8);
                        print(fig,strcat(outputFolder,"Heatmaps/Combined/Heatmap_Antenna_P",num2str(receiversList(recevierIdx)),representationName,".pdf"),'-dpdf');
                end
        
                % Heatmaps for each channel and antenna average RSS
                for recevierIdx = 1:4
                    for chId = 37:1:39
                        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
                        image(coordinatesX,fliplr(coordinatesY),rssMatrix(:,:,chId-36,recevierIdx),'CDataMapping','scaled')
                        c = colorbar;
                        c.Label.String = 'RSS (dBm)';
                        hold on
                        plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',35,'Color','k');
                        hold on
                        %text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
                        
                        yticks(coordinatesY);
                        yticklabels(string(fliplr(coordinatesY)))
                        ax = gca;
                        ax.FontSize = plotUtils.bigFigure.ticsSize;
                    
                        xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %title(methodName,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
                        title(strcat("Channel - ",num2str(chId)),'FontSize',20)
                        print(fig,strcat(outputFolder,"/Heatmaps/Individual_MeanRSS/Heatmap_Channel_",num2str(chId),"_Antenna_P",num2str(receiversList(recevierIdx)),representationName,".pdf"),'-dpdf');
                    end
                end 
                % Heatmaps for each channel and antenna average RSS
                for recevierIdx = 1:4
                    for chId = 37:1:39
                        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
                        image(coordinatesX,fliplr(coordinatesY),rssStdMatrix(:,:,chId-36,recevierIdx),'CDataMapping','scaled')
                        c = colorbar;
                        c.Label.String = 'RSS (dBm)';
                        hold on
                        plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
                        hold on
                        text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
                        
                        yticks(coordinatesY);
                        yticklabels(string(fliplr(coordinatesY)))
                        ax = gca;
                        ax.FontSize = plotUtils.bigFigure.ticsSize;
                    
                        xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %title(methodName,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
                        title(strcat("Channel - ",num2str(chId)),'FontSize',20)
                        print(fig,strcat(outputFolder,"/Heatmaps/Individual_StdRSS/Heatmap_Channel_",num2str(chId),"_Antenna_P",num2str(receiversList(recevierIdx)),representationName,".pdf"),'-dpdf');
                    end
                end   
                % Heatmaps for each channel and antenna average RSS
                for recevierIdx = 1:4
                    for chId = 37:1:39
                        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
                        image(coordinatesX,fliplr(coordinatesY),meanNstdMatrix(:,:,chId-36,recevierIdx),'CDataMapping','scaled')
                        c = colorbar;
                        c.Label.String = 'RSS (dBm)';
                        hold on
                        plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
                        hold on
                        text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
                        
                        yticks(coordinatesY);
                        yticklabels(string(fliplr(coordinatesY)))
                        ax = gca;
                        ax.FontSize = plotUtils.bigFigure.ticsSize;
                    
                        xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                        %title(methodName,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
                        title(strcat("Channel - ",num2str(chId)),'FontSize',20)
                        print(fig,strcat(outputFolder,"/Heatmaps/Mean_v_std/Heatmap_Channel_",num2str(chId),"_Antenna_P",num2str(receiversList(recevierIdx)),representationName,".pdf"),'-dpdf');
                    end
                end 
            end
        end
    end

    %% PART 3 - CHANNEL SEPARATION OPTIMIZATION METHODS
    if (flags.repeatSection(3))
        % Analysis full time windows
        [resultsStructure] = completeFingerprintingChannelSeparationAlgorithmAnalysis(dataPath,optimizationOptions,outputPath);
    end

    %% Part 4 Plot Measurement probability 
   
    % plotMeasurementProbability(db,plotUtils);
    if (flags.repeatSection(4))

        load("DATABASES\2024_LopezPastor_SAAEI\matlabData\2024_LopezPastor_SAAEI_LWA.mat"); 
        db.data =  db.data((db.data.campaignId == 1),:);
        flags.distributionFeature = [1 NaN;  137 1; 138 1; 139 1];
        matrixDB = getFingerprintingMatricesFromStaticPositioningDb(db,flags);
        availableMethodsList = [];
        methodsNamesList     = [];

        plotUtils.outputFolder = strcat(outputFolder,"/Measurement_Probability");
        probabilityData = plotMeasurementProbability(db,plotUtils);
    
        trainingRssNoChan = matrixDB.target(1).dbType(1).featureMatrix(:,:,1);
        trainingCdr       = matrixDB.target(1).dbType(1).referenceMatrix(:,1:3);          
        testRssNoChan     = matrixDB.target(1).dbType(3).featureMatrix(:,:,1);     
        testCdr           = matrixDB.target(1).dbType(3).referenceMatrix(:,1:3);
    
        trainingRss = interleaveCols(matrixDB.target(1).dbType(1).featureMatrix(:,:,2),matrixDB.target(1).dbType(1).featureMatrix(:,:,3),matrixDB.target(1).dbType(1).featureMatrix(:,:,4));
        testRss     = interleaveCols(matrixDB.target(1).dbType(3).featureMatrix(:,:,2),matrixDB.target(1).dbType(3).featureMatrix(:,:,3),matrixDB.target(1).dbType(3).featureMatrix(:,:,4));
        methodId    = 1;

        %% NN without channel separation (BaseLine)
        methodId        = methodId+1;
        methodName      = "Baseline";
        predictions     = zeros(size(testRss,1),3);
        predictionTimes = zeros(size(testRss,1),1);
        nRp             = zeros(size(testRss,1),1);
        for i = 1:1:size(testRssNoChan,1)
            predictions(i,:) = wknnFingerprintingPositioning(testRssNoChan(i,:),trainingRssNoChan,trainingCdr,1,1,1);
            f = @() wknnFingerprintingPositioning(testRssNoChan(i,:),trainingRssNoChan,trainingCdr,1,1,1);
            predictionTimes(i) = timeit(f)*1000;
            nRp(i) = size(trainingCdr,1);
        end
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% NN with channel separation in matrix (Each frequency-transmitter combination as a different element)
        methodId           = methodId+1;
        methodName         = "Baseline with channel separation";
        predictions        = zeros(size(testRss,1),3);
        predictionTimes    = zeros(size(testRss,1),1);
        nRp = zeros(size(testRss,1),1);
        for i = 1:1:size(testRssNoChan,1)
            predictions(i,:)  = wknnFingerprintingPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1);
            f = @() wknnFingerprintingPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1);
            predictionTimes(i) = timeit(f)*1000;
            nRp(i) = size(trainingCdr,1);
        end
        [error]         = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
        
        %% ChannelSeparation+PositiveTh
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+PositiveTh";
        rssThreasdholdList = -70:1:-35;
        rssCriteria = @(rss,rssThreashold) rss > rssThreashold;
        [predictions,predictionTimes,~,nRp] = advanceCustomMethod(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss,rssCriteria,0,0);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% ChannelSeparation+NegativeTh
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+NegativeTh";
        rssThreasdholdList = -70:1:-35;
        rssCriteria = @(rss,rssThreashold) rss < rssThreashold;
        [predictions,predictionTimes,~,nRp] = advanceCustomMethod(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss,rssCriteria,0,0);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];

        %% ChannelSeparation+PositiveTh+BeaconMask
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+PositiveTh+BeaconMask";
        rssThreasdholdList = -70:1:-35;
        rssCriteria = @(rss,rssThreashold) rss > rssThreashold;
        [predictions,predictionTimes,~,nRp] = advanceCustomMethod(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss,rssCriteria,1,0);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% ChannelSeparation+Postive+BeaconMask+regionMod
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+Postive+BeaconMask+regionMod";
        rssThreasdholdList = -70:1:-35;
        rssCriteria = @(rss,rssThreashold) rss > rssThreashold;
        [predictions,predictionTimes,~,nRp] = advanceCustomMethod(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss,rssCriteria,1,1);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% ChannelSeparation+Postive+BeaconMask+regionMod
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+CdfTh+m1";
        [predictions,predictionTimes,nRp] = advanceCustomMethod_v2(db,trainingCdr,trainingRss,testCdr,testRss,probabilityData,0,2);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% ChannelSeparation+Postive+BeaconMask+regionMod
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+CdfTh+m2";
        [predictions,predictionTimes,nRp] = advanceCustomMethod_v2(db,trainingCdr,trainingRss,testCdr,testRss,probabilityData,0,1);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        %% ChannelSeparation+Postive+BeaconMask+regionMod
        methodId           = methodId+1;
        methodName         = "ChannelSeparation+CdfTh+m3";
        [predictions,predictionTimes,nRp] = advanceCustomMethod_v2(db,trainingCdr,trainingRss,testCdr,testRss,probabilityData,0,3);
        [error]            = computePositioningError(predictions, testCdr);
        predictionTimes = predictionTimes(predictionTimes<prctile(predictionTimes,98));
        results.method(methodId).errorDistribution             = error.error2D;
        results.method(methodId).computationalTimeDistribution = predictionTimes;
        results.method(methodId).nRp = nRp;
        disp(methodName)
        disp(strcat(" -> Mean error: ",num2str(error.m2dErr,plotUtils.numberFormat),"(",num2str(error.m2dStd,plotUtils.numberFormat) ,") m, Computational Time: ",num2str(mean(predictionTimes),plotUtils.numberFormat2), " (",num2str(std(predictionTimes),plotUtils.numberFormat2), ") ms"));
        availableMethodsList = [availableMethodsList methodId];
        methodsNamesList     = [methodsNamesList; methodName];
    
        for  methodId = availableMethodsList
            resultsMatrix = [resultsMatrix; mean(results.method(methodId).errorDistribution) ...
                                            std(results.method(methodId).errorDistribution) ...
                                            mean(results.method(methodId).computationalTimeDistribution) ...
                                            std(results.method(methodId).computationalTimeDistribution) ...
                                            mean(results.method(methodId).nRp) ...
                                            std(results.method(methodId).nRp)];
        end
    
        %% Comparative table
        % Latex table
        dt = struct;
        dt.columnNames       = ["Method", "Mear error (m)", "Mean time (ms)" ,"Mean # RP"];                                                  
        dt.rowNames          = methodsNamesList;                                                     
        dt.valuesMatrix      = resultsMatrix(:,boolean([1 0 1 0 1 0]));                 
        dt.valuesFormat      = ["%s" "%.2f"  "%.4f" "%d"];
        dt.stdMatrix         = resultsMatrix(:,boolean([0 1 0 1 0 1]));
        dt.stdFormat         = defs.tables.losnlos1.stdFormat;
        dt.verticalSeparator = "c|ccc";                                               
        dt.lineseparators    = ["%s" "%.2f"  "%.4f" "%d"];                                  
        dt.outputPath        = strcat(outputFolder,"/Tables/proposedMethodsResults.tex");                        
        dt.tableCaption      = strcat("Error and computational time of the proposed methods"); 
        dt.tableLabel        = strcat("table:",projectName,"_proposedMethodsResults");                                
        matlabTableToLatexTable(dt);
        % Matlab table
        columnNames = ["Method", "Mear error (m)", "Std error (m)", "Mean time (ms)", "Std time (ms)", "Mean #Rp", "Std #RP"];
        resultsTable = table(methodsNamesList, resultsMatrix(:,1), resultsMatrix(:,2),resultsMatrix(:,3),resultsMatrix(:,4),resultsMatrix(:,5),resultsMatrix(:,6), 'VariableNames', columnNames);
        disp("   ")
        disp(resultsTable)
    
        % Tabla normalizada
        resultsMatrix(:,1) = resultsMatrix(:,1)/resultsMatrix(1,1);
        resultsMatrix(:,2) = resultsMatrix(:,2)/resultsMatrix(1,2);
        resultsMatrix(:,3) = resultsMatrix(:,3)/resultsMatrix(1,3);
        resultsMatrix(:,4) = resultsMatrix(:,4)/resultsMatrix(1,4);
        resultsMatrix(:,5) = resultsMatrix(:,5)/resultsMatrix(1,5);
       resultsTableN = table(methodsNamesList, resultsMatrix(:,1), resultsMatrix(:,2),resultsMatrix(:,3),resultsMatrix(:,4),resultsMatrix(:,5),resultsMatrix(:,6), 'VariableNames', columnNames);
        disp("   ")
        disp(resultsTableN)
    
        %% Summary plots
        plotUtils.outputFolder = "Results\COLAB_UPCT_UEx\Proposed_Methods";
        plotUtils.plotName     = "CDF_All_fingerprintingPositioningError";
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','on'); 
        legendText = [];
        for methodId = availableMethodsList
             aux = results.method(methodId).errorDistribution;
             h(methodId) = cdfplot(aux);
             hold on
             set(h(methodId), 'LineStyle', '-', 'Color', plotUtils.colors(methodId,:),'LineWidth',4);
             hold on
        end
        title("Positioning accuracy CDF",'FontSize',plotUtils.titleSize,'FontName','Times New Roman')
        xlabel("Error (m)",'FontName','Times New Roman','FontSize',plotUtils.labelSize)
        ylabel("Probability",'FontName','Times New Roman','FontSize',plotUtils.labelSize)
        legend(h,methodsNamesList,'location','northoutside','NumColumns',ceil(size(methodsNamesList,1)/2));
        print(fig,strcat(plotUtils.outputFolder,"/",plotUtils.plotName,".pdf"),'-dpdf');
    
        plotUtils.outputFolder = "Results\COLAB_UPCT_UEx\Proposed_Methods";
        plotUtils.plotName = "CDF_All_fingerprintingPositioningComputationalTime";
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','on'); 
        for methodId = availableMethodsList
             aux = results.method(methodId).computationalTimeDistribution;
             h(methodId) = cdfplot(aux);
             hold on
             set(h(methodId), 'LineStyle', '-', 'Color',plotUtils.colors(methodId,:),'LineWidth',4);
             hold on
        end
        title("Computational Time CDF",'FontSize',plotUtils.titleSize,'FontName','Times New Roman')
        xlabel("Time (ms)",'FontName','Times New Roman','FontSize',plotUtils.labelSize)
        ylabel("Probability",'FontName','Times New Roman','FontSize',plotUtils.labelSize)
        legend(h,methodsNamesList,'location','northoutside','NumColumns',ceil(size(methodsNamesList,1)/2));
        print(fig,strcat(plotUtils.outputFolder,"/",plotUtils.plotName,".pdf"),'-dpdf');

    end
    % Plots
    %regionPlots(db,receiversList,bestThreashold);

function regionPlots(db,receiversList,rssThreasdhold)

    [rssHeatMapMatrix, ~, coordinatesHeatMapMatrix] = createHeatmaps(db,receiversList,1);

    % Plots
    threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,1);
    subplotWidth = 0.28;
    subplotHeight = 0.4;
    positions = [ ...
        0.05 0.07 subplotWidth subplotHeight; ...
        0.35 0.07 subplotWidth subplotHeight; ...
        0.65 0.07 subplotWidth subplotHeight; ...
        0.05 0.5 subplotWidth subplotHeight; ...
        0.35 0.5 subplotWidth subplotHeight; ...
        0.65 0.5 subplotWidth subplotHeight];
    labelFontSize = 14;
    for recevierIdx  = 1:1:length(receiversList)
        fig = figure('PaperUnits','centimeters','PaperSize',[29.7,21],'PaperPosition',[0 0 29.7 21],'visible','off'); 
        for chId = 1:1:3

            subplot('Position',positions((chId),:))
            image(coordinatesX,fliplr(coordinatesY),rssMatrix(:,:,chId,recevierIdx),'CDataMapping','scaled') 
            %c = colorbar;
            %c.Label.String = 'RSS (dBm)';
            hold on
            plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
            hold on
            text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
            %yticks(coordinatesY);
            %yticklabels(string(fliplr(coordinatesY)))
             xlabel("x (m)",'FontName','Times New Roman','FontSize',labelFontSize)
                if (chId == 1)
                    ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                else
                    set(gca, 'YTickLabel', []);
                end
                ax = gca;
                ax.FontSize = labelFontSize-3;
    
                if(chId == 3)
                    c = colorbar('Position', [0.935 0.07 0.02 subplotHeight]);
                    c.Label.String   = 'Mean RSS (dBm)';
                    c.FontSize       = labelFontSize-3;
                    c.Label.FontSize = labelFontSize;
                end

            subplot('Position',positions((chId)+3,:))
            auxFilterMatrix = boolean(threasholdMatrix(:,:,chId,recevierIdx));
            auxRssMatrix = rssMatrix(:,:,chId,recevierIdx);
            auxRssMatrix(~auxFilterMatrix) = 0;
            auxRssMatrix(auxFilterMatrix) = 1;
            image(coordinatesX,fliplr(coordinatesY),auxRssMatrix,'CDataMapping','scaled') 
            %c = colorbar;
            %c.Label.String = 'RSS (dBm)';
            hold on
            plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
            hold on
            text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
            set(gca, 'XTickLabel', []);
            if (chId == 1)
                ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                ax = gca;
                ax.FontSize = labelFontSize;
            else
                set(gca, 'YTickLabel', []);
            end

            title(strcat("Ch - ",num2str(chId+36)),'FontName','Times New Roman','FontSize',labelFontSize+4);

            %if(chId == 3)
            %    c = colorbar('Position', [0.935 0.5 0.02 subplotHeight]);
            %    c.Label.String   = 'Std RSS (dBm)';
            %    c.FontSize       = labelFontSize-3;
            %    c.Label.FontSize = labelFontSize;
            %end

        end
        sgtitle(strcat("Antenna P",num2str(receiversList(recevierIdx))),'FontSize',16);
        print(fig,strcat(outputFolder,"/Heatmaps/Restriction_channels/Heatmap_Channel_","_Antenna_P",num2str(receiversList(recevierIdx)),".pdf"),'-dpdf');
    end
end

function plotPositionProcess(coordinatesHeatMapMatrix,mask,predictions,testCdr,i,outputFolder)

    errorInPosition = sqrt(sum((testCdr(i,:)-predictions(i,:)).^2));

    plotUtils       = getPlotUtils();
    fig = figure('PaperUnits','centimeters','PaperSize',[29.7,21],'PaperPosition',[0 0 29.7 21],'visible','off'); 
    regionPlot = ones(size(coordinatesHeatMapMatrix,1),size(coordinatesHeatMapMatrix,2));
    regionPlot(mask == 0) = 0;
    xCoordinateList = unique(coordinatesHeatMapMatrix(:,:,1),'rows');
    yCoordinateList = unique(coordinatesHeatMapMatrix(:,:,2)','rows');
    image(xCoordinateList,yCoordinateList,regionPlot,'CDataMapping','scaled');
    c = colorbar;
    c.Label.String = 'Mask';
    hold on
    h(1) = plot(predictions(i,1),predictions(i,2),'x','MarkerSize',30);
    hold on
    h(2) =  plot(testCdr(i,1),testCdr(i,2),'o','MarkerSize',30);
    ax = gca;
    ax.FontSize = plotUtils.bigFigure.ticsSize;
    xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
    ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
    title(strcat("Positioning Point ",num2str(i)),'FontSize',20)
    legend(h,{"Estimation","Real position"},'location','northoutside','NumColumns',3);
    if (errorInPosition < 1.5)
        print(fig,strcat(outputFolder,"/Heatmaps/Positioning_Points/Positioning_Points_error_",num2str(i),".pdf"),'-dpdf');
    else
        print(fig,strcat(outputFolder,"/Heatmaps/Positioning_Points/xxx_Positioning_Points_error_",num2str(i),".pdf"),'-dpdf');
    end

end




%{
function main_colab_upct_1()
%{
    Thos function implements the same analysis desinged for the project
    ESWA 2021, in which all available algorithms were tested over several
    DB. In the original project only 4 DB were tested, here all available
    DB are tested.

    Here no differences between Channels are considered since this analysis
    can be performed for both BLE and Wi-Fi RSS databases. Only the mean or
    average RSS is used.
%}

    clc
    clear all
    repeatComputing = false;

    % Constans and definitions
    addpath("Matlab","Matlab\Indoor_Positioning","Matlab\utils","Matlab\statistics")
    defs  = getRssPositioningConstants();
    outputFolder = "Results/COLAB_UPCT_UEx";
    projectName  = "COLAB_UPCT_UEx";

    % Data loading
    db_fslwa      = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_FSLWAs.mat');
    db_monopoles  = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_Monopoles.mat');
    db_fslwa      = db_fslwa.db;
    db_monopoles  = db_monopoles.db;
    targetIdx     = 1;
    listOfMethods = [1 2 3 4 5 6 7 8 9];

    results      = zeros(14,4,5);
    resultsStd   = zeros(14,4,5);
    resultStruct  = struct;
    trainingTime = 60;

    % Methods names
    methodNames = {'NN baseline', ...
                       'Wk-NN', ...
                       'Experimental Measurement Probability', ...
                       'Support Vector Machine (SVM)', ...
                       'Neural Networks (NNet)', ...
                       'Random Forest (RF)', ...
                       'Gaussian Process Regression', ...
                       'Matlab Ensemble', ...
                       'Lasso Regression', ...
                       'Matlab kNN'};

    dbNames = {"LWA-SC", "Monopolo-SC","LWA-UC","Monopolos-UC"};

    if (repeatComputing)
        for dbId = [1 2 3 4]
    
            dbSetName = dbNames(dbId);
            
            if(dbId == 1)
                db = db_fslwa;
                filterIdx = 2;
                channelSeparation = 1;
            elseif (dbId == 2)
                db = db_monopoles;
                filterIdx = 2;
                channelSeparation = 1;
            elseif (dbId == 3)
                db = db_fslwa;
                filterIdx = 1;
                channelSeparation = 0;
            elseif (dbId == 4)
                db = db_monopoles;
                filterIdx = 1;
                channelSeparation = 0;
            end
    
            matrixDB = getMatrixFormatFromRawFormat(db,[1 nan; defs.rssFilter.joinMatrix nan]); 
            matrixDBF1     = filterStdMatrixFormat(matrixDB,defs.matrixFormatFilter.onlyFirstCampaing);
            
                trainingRss = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTraining)...
                    .rssFilter(filterIdx).rssMatrix;
                trainingCdr = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTraining)...
                    .rssFilter(filterIdx).cdrMatrix;
                testRss = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).rssMatrix;
                testCdr = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).cdrMatrix;
    
            %% Selection of best models for each DB
            [~, bestHypeParamsWknn]                = optimizeWknnBasedPositioning(trainingRss,testRss,trainingCdr,testCdr);
            [~, bestHypeParamsExpMeasurementProb]  = optimizeRssExperimentalMeasurementProbabilityBasedPositioning(db,testRss,testCdr,channelSeparation);
            [~, ~,bestSvmModel]                    = optimizeRssSvmPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            [~, ~,bestNnetModel]                   = optimizeRssNeuralNetworkPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            [~, ~,bestRfModel]                     = optimizeRssDecisionTreePositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            [~, ~, bestGrpModel]                   = optimizeRssGaussianProcessPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            [~, ~, bestMatlabEnsembleModel]        = optimizeRssMatlabEnsemblePositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            [~, ~, bestLinearModel]                = optimizeRssLinearModelPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            
            %[~, ~, bestLassoModel]                 = optimizeRssLassoPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            %[~, ~, bestMatlabKnnModel]             = optimizeRssMatlabKnnPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
                
            %% Final results
            for positioningMethodId = listOfMethods
                for campaingId = db.metadata.campaing_Lst'
    
                matrixDBF     = filterStdMatrixFormat(matrixDB,[defs.matrixFormatFilter.campaing campaingId]);
                testRss = matrixDBF.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).rssMatrix;
                testCdr = matrixDBF.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).cdrMatrix;
    
                    switch positioningMethodId
                        case 1 % NN Base line
                            prediction = wknnFingerprintingPositioning(testRss,trainingRss,trainingCdr,1,1,1);
                        case 2
                            prediction = wknnFingerprintingPositioning(testRss,trainingRss,trainingCdr,bestHypeParamsWknn(1),bestHypeParamsWknn(2),bestHypeParamsWknn(3),1);
                        case 3 % Probability based
                            [measurementProbabilityMatrix, measurementCoordinates,rssEdges] = createRssHistogramProbabilityMatrix(db,1,bestHypeParamsExpMeasurementProb(1),bestHypeParamsExpMeasurementProb(2),channelSeparation);
                            prediction = rssExpMeasurementProbBasedPositioning(measurementProbabilityMatrix, measurementCoordinates,rssEdges,testRss,bestHypeParamsExpMeasurementProb(3),channelSeparation);
                        case 4 % SVM
                             prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestSvmModel.xModel,bestSvmModel.yModel,bestSvmModel.zModel,testRss);
                        case 5 % NN
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestNnetModel.xModel,bestNnetModel.yModel,bestNnetModel.zModel,testRss);
                        case 6 % RF
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestRfModel.xModel,bestRfModel.yModel,bestRfModel.zModel,testRss);
                        case 7 % Gaussian Process Regression 
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestGrpModel.xModel,bestGrpModel.yModel,bestGrpModel.zModel,testRss);
                        case 8 % Matlab Ensemble Model 
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestMatlabEnsembleModel.xModel,bestMatlabEnsembleModel.yModel,bestMatlabEnsembleModel.zModel,testRss);
                        case 9 % Linear Model
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestLinearModel.xModel,bestLinearModel.yModel,bestLinearModel.zModel,testRss);
                        case 10 % Lasso Model
                            %prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestLassoModel.xModel,bestLassoModel.yModel,bestLassoModel.zModel,testRss);
                        case 11 % Matlab kNN model
                            prediction = estimatePositionUsingXyzMachineLearningBasedModels(bestMatlabKnnModel.xModel,bestMatlabKnnModel.yModel,bestMatlabKnnModel.zModel,testRss);
                    end
                    [error] = computePositioningError(prediction, testCdr);
                    results(campaingId,dbId,positioningMethodId)    = [error.m3dErr];
                    resultsStd(campaingId,dbId,positioningMethodId) = [error.m3dStd];
                end
                results(end,dbId,positioningMethodId)    = mean(results(1:13,dbId,positioningMethodId));
                resultsStd(end,dbId,positioningMethodId) = std(results(1:13,dbId,positioningMethodId));
                resultStruct.db(dbId).method(positioningMethodId).campaing(campaingId).error = error;
                resultStruct.results    = results;
                resultStruct.resultsStd = resultsStd;
    
                % Results are saved
                save(strcat(outputFolder,"/resultStruct.mat,"),'-struct','resultStruct');
            end
        end
    end

    resultStruct = load('Results\COLAB_UPCT_UEx\resultStruct.mat');
    results = resultStruct.results;
    resultsStd = resultStruct.resultsStd;

    % Results table and Figures
    for positioningMethodId = listOfMethods

        methodName = string(methodNames(positioningMethodId));

        %%  Tables
        % Table 1: Error for each test set
            columnNames = {'Test set','LWA SC','Monopolos SC','LWA UC','Monopolos UC'};
            rowNames    = {'Día 1','Día 8','Día 14','Día 14 muebles','Día 21','Día 21 muebles','Día 28','Día 28 muebles','Día 51','Día 51 muebles','Día 86','Día 94','Día 94 muebles','Todos'};
            formats     = ["%s",'%.2f','%.2f','%.2f','%.2f'];
            dt = struct;
            dt.columnNames       = columnNames;                                                  
            dt.rowNames          = rowNames;                                                     
            dt.valuesMatrix      = results(:,:,positioningMethodId);                 
            dt.valuesFormat      = formats;
            dt.lineseparators    = [0 0 0 0 0 0 0 0 0 0 0 0 1 0 ]; 
            dt.stdMatrix         = resultsStd(:,:,positioningMethodId);
            dt.stdFormat         = formats;
            dt.verticalSeparator = "c|cccc";                                                                                 
            dt.outputPath        = strcat(outputFolder,"/table_matrix_combination_comparative_",methodName,".tex");                        
            dt.tableCaption      = strcat("Positioning results and standard deviation in meters for positioning using ",methodName); 
            dt.tableLabel        = strcat(projectName,"_positioning_results_matrix_combination_comparative_",methodName);                                   
            matlabTableToLatexTable(dt);
        %---------------------------------------------------------------------------------------------------
    
        %% Figures
        plotUtils = getPlotUtils();
    
        % Figure 1 - Error for each test set 4 DBs
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
           
            plot(1:1:13,results(1:13,1,positioningMethodId),'*-','Color',plotUtils.colors(1,:),'Li')
            hold on
            plot(1:1:13,results(1:13,2,positioningMethodId),'*-','Color',plotUtils.colors(2,:))
            hold on
            plot(1:1:13,results(1:13,3,positioningMethodId),'*-','Color',plotUtils.colors(3,:))
            hold on
            plot(1:1:13,results(1:13,4,positioningMethodId),'*-','Color',plotUtils.colors(4,:))
            hold on
        
            xticks(1:1:13);
            xticklabels(rowNames(1:13));
            xtickangle(45)
            ax = gca;
            ax.FontSize = plotUtils.bigFigure.ticsSize;
        
            xlabel("Test set",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            ylabel("Error (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            title(methodName,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
            Lgnd = legend(columnNames(2:end),'Location','NorthOutside','FontName', 'Times New Roman','FontSize',plotUtils.bigFigure.legendSize);
            Lgnd.NumColumns = 4;
            print(fig,strcat(outputFolder,"/fig_matrix_combination_comparative_",methodName,".pdf"),'-dpdf');
        %------------------------------------------------------------------------------------------------------------

        % CDF Plot
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
            h(1) = cdfplot(resultStruct.db(1).method(positioningMethodId).campaing(1).error.error3D);
            hold on
            h(2) = cdfplot(resultStruct.db(2).method(positioningMethodId).campaing(1).error.error3D);
            hold on
            h(3) = cdfplot(resultStruct.db(3).method(positioningMethodId).campaing(1).error.error3D);
            hold on
            h(4) = cdfplot(resultStruct.db(4).method(positioningMethodId).campaing(1).error.error3D);

            set( h(1), 'LineStyle', '-', 'Color',  plotUtils.colors(1,:),'z')
            set( h(2), 'LineStyle', '-', 'Color', plotUtils.colors(2,:))
            set( h(3), 'LineStyle', '-', 'Color', plotUtils.colors(3,:))
            set( h(4), 'LineStyle', '-', 'Color', plotUtils.colors(4,:))
            
            ax = gca;
            ax.FontSize = plotUtils.bigFigure.ticsSize;
            xlabel("Error (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            ylabel("Probabiity ",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            title(strcat("Día 1 - ", methodName),'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
            Lgnd = legend(columnNames(2:end),'Location','NorthOutside','FontName', 'Times New Roman','FontSize',plotUtils.bigFigure.legendSize);
            Lgnd.NumColumns = 4;
            print(fig,strcat(outputFolder,"/fig_CDF_matrix_combination_comparative_",methodName,".pdf"),'-dpdf');

    end

    resultStruct = struct;
    resultStruct.results = results;
    resultStruct.resultsStd = resultsStd;
    save(strcat(outputFolder,"/matrix_combination_results_",".mat"),'-struct','resultStruct');

    %% Best resuls table
    allMeanResults = [];
    allStdResults  = [];
    for positioningMethodId = 1:1:size(listOfMethods,2)
        allMeanResults = [allMeanResults; results(end,:,positioningMethodId)]; 
        allStdResults  = [allStdResults; resultsStd(end,:,positioningMethodId)];
    end
    columnNames = {'Test set','LWA SC','Monopolos SC','LWA UC','Monopolos UC'};
    rowNames    = methodNames;
    formats     = ["%s",'%.2f','%.2f','%.2f','%.2f'];
    dt = struct;
    dt.columnNames       = columnNames;                                                  
    dt.rowNames          = rowNames;                                                     
    dt.valuesMatrix      = allMeanResults;                 
    dt.valuesFormat      = formats;
    dt.lineseparators    = [0 0 0 0 0 0 0 0 0 0]; 
    dt.stdMatrix         = allStdResults;
    dt.stdFormat         = formats;
    dt.verticalSeparator = "c|cccc";                                                                                 
    dt.outputPath        = strcat(outputFolder,"/table_matrix_combination_comparative_average.tex");                        
    dt.tableCaption      = strcat("Positioning results and standard deviation in meters for positioning for all methods (average results) "); 
    dt.tableLabel        = strcat(projectName,"_positioning_results_matrix_combination_comparative_average");                                   
    matlabTableToLatexTable(dt);
end



function main_colab_upct_2()
%{
    Thos function implements the same analysis desinged for the project
    ESWA 2021, in which all available algorithms were tested over several
    DB. In the original project only 4 DB were tested, here all available
    DB are tested.

    Here no differences between Channels are considered since this analysis
    can be performed for both BLE and Wi-Fi RSS databases. Only the mean or
    average RSS is used.
%}

    clc
    clear all

    % Constans and definitions
    defs  = getRssPositioningConstants();
    outputFolder = "Results/COLAB_UPCT_UEx";
    projectName  = "COLAB_UPCT_UEx";

    db_fslwa      = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_FSLWAs.mat');
    db_monopoles  = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_Monopoles.mat');
    db_fslwa      = db_fslwa.db;
    db_monopoles  = db_monopoles.db;
    targetIdx     = 1;
    listOfMethods = [2];
    trainingTime  = 60;

    dbNames = {'FSLWA','Monopolos'};
    methodNames = {"NN baseline","Correlation baseline","Wk-NN","Support Vector Machine (SVM)","Neural Networks (NNet)","Random Forest (RF)"};

    results    = zeros(14,10,2);
    resultsStd = zeros(14,10,2);
    for dbId = [1 2]

        if(dbId == 1)
            db = db_fslwa;
        else 
            db = db_monopoles;
        end

        channelCombinationsId = [defs.stats.meanValue nan; ...
                                 defs.rssFilter.onlyChannel37 1; ...
                                 defs.rssFilter.onlyChannel38 1; ...
                                 defs.rssFilter.onlyChannel39 1; ...
                                 defs.rssFilter.averageBetweenChannels nan; ...
                                 defs.rssFilter.weightedByNumberOfMeasurements nan; ...
                                 defs.rssFilter.channelWithHighestRSS 1; ...
                                 defs.rssFilter.channelWithMoreMeasurements 1; ...
                                 defs.rssFilter.channelWithLessStd ; ...
                                 defs.rssFilter.channelWithMoreStd];
       channelCombinationsNames = {'Base line', 'Only 37', 'Only 38', 'Only 39', 'Average between channels','Weighted by # Measurements','Highest RSS','Channel with more measurements','Channel with more std','Channel with less std'};
       matrixDB = getMatrixFormatFromRawFormat(db,channelCombinationsId);
        
       for filterIdx = 1:1:size(channelCombinationsId,1)

           matrixDBF1     = filterStdMatrixFormat(matrixDB,defs.matrixFormatFilter.onlyFirstCampaing);
            
                trainingRss = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTraining)...
                    .rssFilter(filterIdx).rssMatrix;
                trainingCdr = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTraining)...
                    .rssFilter(filterIdx).cdrMatrix;
                testRss = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).rssMatrix;
                testCdr = matrixDBF1.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).cdrMatrix;
    
            %% Selection of best models for each DB
            [~, bestHypeParamsWknn]                = optimizeWknnBasedPositioning(trainingRss,testRss,trainingCdr,testCdr);
            %[~, bestHypeParamsSvm,bestSvmModel]   = optimizeRssSvmPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            %[~, bestHypeParamsNnet,bestNnetModel] = optimizeRssNeuralNetworkPositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
            %[~, betstHypeParamsRf,bestRfModel]    = optimizeRssDecisionTreePositioning(trainingRss,trainingCdr,testRss,testCdr,trainingTime);
           
            %% Final results
            for positioningMethods = listOfMethods
                for campaingId = db.metadata.campaing_Lst'
    
                matrixDBF     = filterStdMatrixFormat(matrixDB,[defs.matrixFormatFilter.campaing campaingId]);
                testRss = matrixDBF.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).rssMatrix;
                testCdr = matrixDBF.target(targetIdx) ...
                    .measurementType(defs.measurementTypes.staticTest)...
                    .rssFilter(filterIdx).cdrMatrix;
    
                    switch positioningMethods
                        case 1 % NN Base line
                            prediction = wknnFingerprintingPositioning(testRss,trainingRss,trainingCdr,1,1,1);
                        case 2
                            [prediction,~]  = wknnFingerprintingPositioning(testRss,trainingRss,trainingCdr,bestHypeParamsWknn(1),bestHypeParamsWknn(2),bestHypeParamsWknn(3),1);
                        case 3 % SVM
                             [prediction,~] = estimatePositionUsingXyzMachineLearningBasedModels(bestSvmModel.xModel,bestSvmModel.yModel,bestSvmModel.zModel,testRss);
                        case 4 % NN
                            [prediction,~]  = estimatePositionUsingXyzMachineLearningBasedModels(bestNnetModel.xModel,bestNnetModel.yModel,bestNnetModel.zModel,testRss);
                        case 5 % RF
                            [prediction,~]  = estimatePositionUsingXyzMachineLearningBasedModels(bestRfModel.xModel,bestRfModel.yModel,bestRfModel.zModel,testRss);
                    end
                    [error] = computePositioningError(prediction, testCdr);
                    results(campaingId,filterIdx,dbId) = [error.m3dErr];
                    resultsStd(campaingId,filterIdx,dbId) = [error.m3dStd];
                end
                results(end,filterIdx,dbId)    = mean(results(1:13,filterIdx,dbId));
                resultsStd(end,filterIdx,dbId) = std(results(1:13,filterIdx,dbId));
            end
        end
    end

    % Results table and Figures
    for dbIdx = 1:2

        dbName = string(dbNames(dbIdx));

        %%  Tables
        % Table 1: Error for each test set
            rowNames    = {'Día 1','Día 8','Día 14','Día 14 muebles','Día 21','Día 21 muebles','Día 28','Día 28 muebles','Día 51','Día 51 muebles','Día 86','Día 94','Día 94 muebles','Todos'};
            formats     = ["%s",'%.2f','%.2f','%.2f','%.2f','%.2f','%.2f','%.2f','%.2f','%.2f','%.2f'];
            channelCombinationsNames = {'Test set' 'Base line', 'Only 37', 'Only 38', 'Only 39', 'Average between channels','Weighted by # Measurements','Highest RSS','Channel with more measurements','Channel with more std','Channel with less std'};
            dt = struct;
            dt.columnNames       = channelCombinationsNames;                                                  
            dt.rowNames          = rowNames;                                                     
            dt.valuesMatrix      = results(:,:,dbIdx);                 
            dt.valuesFormat      = formats;
            dt.lineseparators    = [0 0 0 0 0 0 0 0 0 0 0 0 1 0 ]; 
            dt.stdMatrix         = resultsStd(:,:,dbIdx);
            dt.stdFormat         = formats;
            dt.verticalSeparator = "c|cccccccccc";                                                                                 
            dt.outputPath        = strcat(outputFolder,"/table_channel_combination_strategies_for_",dbName,".tex");                        
            dt.tableCaption      = strcat("Positioning results and standard deviation in meters for different channel combination strategies for the ",dbName," database"); 
            dt.tableLabel        = strcat(projectName,"_positioning_results_channel_combination_strategies",dbName);                                   
          matlabTableToLatexTable(dt);
        %---------------------------------------------------------------------------------------------------

        %% Figures
        %{
        plotUtils = getPlotUtils();
    
        % Figure 1 - Error for each test set 4 DBs
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','on'); 
           
            plot(1:1:13,results(1:13,1,positioningMethods),'*-','Color',plotUtils.colors(1,:))
            hold on
            plot(1:1:13,results(1:13,2,positioningMethods),'*-','Color',plotUtils.colors(2,:))
            hold on
            plot(1:1:13,results(1:13,3,positioningMethods),'*-','Color',plotUtils.colors(3,:))
            hold on
            plot(1:1:13,results(1:13,4,positioningMethods),'*-','Color',plotUtils.colors(4,:))
            hold on
        
            xticks(1:1:13);
            xticklabels(rowNames(1:13));
            xtickangle(45)
            ax = gca;
            ax.FontSize = plotUtils.bigFigure.ticsSize;
        
            xlabel("Test set",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            ylabel("Error (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            title(methodName,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
            Lgnd = legend(columnNames(2:end),'Location','NorthOutside','FontName', 'Times New Roman','FontSize',plotUtils.bigFigure.legendSize);
            Lgnd.NumColumns = 4;
            print(fig,strcat(outputFolder,"/results_fig_",methodName,".pdf"),'-dpdf');
        %---------------------------------------------------------------------------------------------------  
        %}
    end

    resultStruct = struct;
    resultStruct.results = results;
    resultStruct.resultsStd = resultsStd;
    save(strcat(outputFolder,"/matrix_combination_results_",".mat"),'-struct','resultStruct');

end

function main_colab_upct_3()

    clc
    clear all
    close all
    

    % Constans and definitions
    addpath("Indoor_Positioning","utils","statistics")
    defs  = getConstants();
    outputFolder = "Results/COLAB_UPCT_UEx";
    projectName  = "COLAB_UPCT_UEx";

    % Data loading
    db_fslwa      = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_FSLWAs.mat');
    db_monopoles  = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_Monopoles.mat');
    db_fslwa      = db_fslwa.db;
    db_monopoles  = db_monopoles.db;
    
    
end

function main_colab_upct_4()
%{
    Thos function implements the same analysis desinged for the project
    ESWA 2021, in which all available algorithms were tested over several
    DB. In the original project only 4 DB were tested, here all available
    DB are tested.

    Here no differences between Channels are considered since this analysis
    can be performed for both BLE and Wi-Fi RSS databases. Only the mean or
    average RSS is used.
%}

    clc
    clear all
    plotUtils = getPlotUtils();
    close all

    % Constans and definitions
    addpath("Matlab\RSS_Analysis","Matlab\Indoor_Positioning","Matlab\utils","Matlab\create_PositioningDDBB\");
    defs          = getRssPositioningConstants();
    outputFolder  = "Results/COLAB_UPCT_UEx";
    projectName   = "COLAB_UPCT_UEx";
    db_fslwa      = load('RSS_POSITIONING_DATABASES\00_Matlab_format\UPCT_2024_FSLWAs.mat');
    db_fslwa      = db_fslwa.db;
    db            = db_fslwa;
    targetIdx     = 1;
    listOfMethods = 2;
    trainingTime  = 60;
    labelFontSize            = 20;
    legendFontSize           = 25;
    titleFontSize            = 30;
    channelCombinationsId    = [defs.rssFilter.joinMatrix nan; defs.rssFilter.joinMatrix nan];
    channelCombinationsNames = {'Base line', 'Only 37', 'Only 38', 'Only 39', 'Average between channels','Weighted by # Measurements','Highest RSS','Channel with more measurements','Channel with more std','Channel with less std'};
    matrixDB = getMatrixFormatFromRawFormat(db_fslwa,channelCombinationsId);

    filterIdx = 1;
    matrixDBF1 = filterStdMatrixFormat(matrixDB,defs.matrixFormatFilter.onlyFirstCampaing);

    % Matrix Format
    trainingRss = matrixDBF1.target(targetIdx) ...
        .measurementType(defs.measurementTypes.staticTraining)...
        .rssFilter(filterIdx).rssMatrix;
    trainingCdr = matrixDBF1.target(targetIdx) ...
        .measurementType(defs.measurementTypes.staticTraining)...
        .rssFilter(filterIdx).cdrMatrix;
    testRss = matrixDBF1.target(targetIdx) ...
        .measurementType(defs.measurementTypes.staticTest)...
        .rssFilter(filterIdx).rssMatrix;
    testCdr = matrixDBF1.target(targetIdx) ...
        .measurementType(defs.measurementTypes.staticTest)...
        .rssFilter(filterIdx).cdrMatrix;
    testRssNoChan = matrixDBF1.target(1) ...
        .measurementType(defs.measurementTypes.staticTest)...
        .rssFilter(2).rssMatrix;

    rssThreasdholdList    = -55:1:-26; 
    receiversList         = 1:1:4;

    %% NN with no restrictions (Base line)
    % [~, bestHypeParamsWknn]  = optimizeWknnBasedPositioning(trainingRss,testRss,trainingCdr,testCdr);
    [predictions,time]  = wknnFingerprintingPositioning(testRss,trainingRss,trainingCdr,1,1,1);
    [error]   = computePositioningError(predictions, testCdr);
    disp(strcat(" Baseline - ",num2str(error.m2dErr)," Computational Time (ms): ",num2str(mean(time)*1000)));
    baseLineErrorDistribution  = error.error2D;
    baseLineComputationalTimes = time;

    %% NN with max RSS region restriction
    % Por ahora voy a descartar esta opción ya que tampoco aporta mucho.
    % [method1ErrorDistribution, method1ComputationalTimes, bestThreadshold] = method1_rpRestrictionUsingAntennaMaximumWithoutChannels(db,receiversList,rssThreasdholdList,testRssNoChan,trainingCdr,trainingRss,testCdr,testRss);

    %% WkNN with max channel RSS restriction
    [method2ErrorDistribution, method2ComputationalTimes, bestThreashold] = method2_rpRestrictionUsingAntennaAndChannelMaximum(db,receiversList,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss);
    
     % CDF PLOT
     fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
     h(1) = cdfplot(baseLineErrorDistribution);
     hold on
     h(2) = cdfplot(method1ErrorDistribution);
     hold on
     h(3) = cdfplot(method2ErrorDistribution);
     hold on
     set( h(1), 'LineStyle', '-', 'Color', 'r','LineWidth',4);
     set( h(2), 'LineStyle', '-', 'Color', 'g','LineWidth',4);
     set( h(3), 'LineStyle', '-', 'Color', 'b','LineWidth',4);
     xlabel("Error (m)",'FontName','Times New Roman','FontSize',labelFontSize)
     ylabel("Probability",'FontName','Times New Roman','FontSize',labelFontSize)
     %title("Error CDF",'FontName','Times New Roman','FontSize',titleFontSize)
          title(" ")
     legend({"1-NN","Reduction without channels","Reduction with channels"},'location','northoutside','NumColumns',3);
     print(fig,strcat(outputFolder,"/ErrorCDF.pdf"),'-dpdf');

      % CDF PLOT
     fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
     h(1) = cdfplot(baseLineComputationalTimes*1000);
     hold on
     h(2) = cdfplot(method1ComputationalTimes*1000);
     hold on
     h(3) = cdfplot(method2ComputationalTimes*1000);
     hold on
     set( h(1), 'LineStyle', '-', 'Color', 'r','LineWidth',4);
     set( h(2), 'LineStyle', '-', 'Color', 'g','LineWidth',4);
     set( h(3), 'LineStyle', '-', 'Color', 'b','LineWidth',4);
     xlim([0 max(method1ComputationalTimes*1000)]);
     xlabel("Error (m)",'FontName','Times New Roman','FontSize',labelFontSize)
     ylabel("Probability",'FontName','Times New Roman','FontSize',labelFontSize)
     %title("Error CDF",'FontName','Times New Roman','FontSize',titleFontSize)
     title(" ")
     legend({"1-NN","Reduction without channels","Reduction with channels"},'location','northoutside','NumColumns',3);
     print(fig,strcat(outputFolder,"/TimeCDF.pdf"),'-dpdf');

     % Plots
     regionPlots(db,receiversList,bestThreashold);
    end

function regionPlots(db,receiversList,rssThreasdhold)

    [rssHeatMapMatrix, ~, coordinatesHeatMapMatrix] = createHeatmaps(db,receiversList,1);

    % Plots
    threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,1);
    subplotWidth = 0.28;
    subplotHeight = 0.4;
    positions = [ ...
        0.05 0.07 subplotWidth subplotHeight; ...
        0.35 0.07 subplotWidth subplotHeight; ...
        0.65 0.07 subplotWidth subplotHeight; ...
        0.05 0.5 subplotWidth subplotHeight; ...
        0.35 0.5 subplotWidth subplotHeight; ...
        0.65 0.5 subplotWidth subplotHeight];
    labelFontSize = 14;
    for recevierIdx  = 1:1:length(receiversList)
        fig = figure('PaperUnits','centimeters','PaperSize',[29.7,21],'PaperPosition',[0 0 29.7 21],'visible','off'); 
        for chId = 1:1:3

            subplot('Position',positions((chId),:))
            image(coordinatesX,fliplr(coordinatesY),rssMatrix(:,:,chId,recevierIdx),'CDataMapping','scaled') 
            %c = colorbar;
            %c.Label.String = 'RSS (dBm)';
            hold on
            plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
            hold on
            text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
            %yticks(coordinatesY);
            %yticklabels(string(fliplr(coordinatesY)))
             xlabel("x (m)",'FontName','Times New Roman','FontSize',labelFontSize)
                if (chId == 1)
                    ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                else
                    set(gca, 'YTickLabel', []);
                end
                ax = gca;
                ax.FontSize = labelFontSize-3;
    
                if(chId == 3)
                    c = colorbar('Position', [0.935 0.07 0.02 subplotHeight]);
                    c.Label.String   = 'Mean RSS (dBm)';
                    c.FontSize       = labelFontSize-3;
                    c.Label.FontSize = labelFontSize;
                end

            subplot('Position',positions((chId)+3,:))
            auxFilterMatrix = boolean(threasholdMatrix(:,:,chId,recevierIdx));
            auxRssMatrix = rssMatrix(:,:,chId,recevierIdx);
            auxRssMatrix(~auxFilterMatrix) = 0;
            auxRssMatrix(auxFilterMatrix) = 1;
            image(coordinatesX,fliplr(coordinatesY),auxRssMatrix,'CDataMapping','scaled') 
            %c = colorbar;
            %c.Label.String = 'RSS (dBm)';
            hold on
            plot(db.metadata.receiversPositions(recevierIdx,1), db.metadata.receiversPositions(recevierIdx,2),'x','MarkerSize',20,'Color','k');
            hold on
            text(db.metadata.receiversPositions(recevierIdx,1)-0.1, db.metadata.receiversPositions(recevierIdx,2)-0.5,strcat("P",num2str(receiversList(recevierIdx))),"FontSize",15);
            set(gca, 'XTickLabel', []);
            if (chId == 1)
                ylabel("y (m)",'FontName','Times New Roman','FontSize',labelFontSize);
                ax = gca;
                ax.FontSize = labelFontSize;
            else
                set(gca, 'YTickLabel', []);
            end

            title(strcat("Ch - ",num2str(chId+36)),'FontName','Times New Roman','FontSize',labelFontSize+4);

            %if(chId == 3)
            %    c = colorbar('Position', [0.935 0.5 0.02 subplotHeight]);
            %    c.Label.String   = 'Std RSS (dBm)';
            %    c.FontSize       = labelFontSize-3;
            %    c.Label.FontSize = labelFontSize;
            %end

        end
        sgtitle(strcat("Antenna P",num2str(receiversList(recevierIdx))),'FontSize',16);
        print(fig,strcat(outputFolder,"/Heatmaps/Restriction_channels/Heatmap_Channel_","_Antenna_P",num2str(receiversList(recevierIdx)),".pdf"),'-dpdf');
    end
end

function [method1ErrorDistribution, method1ComputationalTimes, bestThreashold] = method1_rpRestrictionUsingAntennaMaximumWithoutChannels(db,receiversList,rssThreasdholdList,testRssNoChan,trainingCdr,trainingRss,testCdr,testRss)

    % 1) Heatmap creations
    [rssHeatMapMatrix, rssStdHeatMapMatrix, coordinatesHeatMapMatrix] = createHeatmaps(db,receiversList,0);

    % Loop over all possible threashold values
    results = zeros(length(rssThreasdholdList),2);
    for thIdx = 1:1:size(rssThreasdholdList,2)

        % Regions
        rssThreasdhold   = rssThreasdholdList(thIdx);
        threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,0);
    
        % Positioning
        predictions     = zeros(size(testRss,1),3);
        predictionTimes = zeros(size(testRss,1),1);

        % Positioning
        for i = 1:1:size(testRssNoChan)
            tic
            availableCdr = createMask(testRssNoChan(i,:),coordinatesHeatMapMatrix,receiversList,rssThreasdhold,threasholdMatrix,0);
            auxTime = toc;
            if (~isempty(availableCdr))
                [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                [prediction, time] = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
                predictions(i,:) = prediction;
                predictionTimes(i) = time + auxTime;
            else
                predictions(i,:) = [nan nan nan];
            end
        end
        [error]          = computePositioningError(predictions, testCdr);
        results(thIdx,1) = error.m2dErr;
        results(thIdx,2) = mean(predictionTimes);
    end

    mindIdx        = find(min(results(:,1)) == results(:,1));
    bestThreashold = rssThreasdholdList(mindIdx);

    % Best option
    threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,bestThreashold,0);
    
    % Positioning
    predictions     = zeros(size(testRss,1),3);
    predictionTimes = zeros(size(testRss,1),1);
    for i = 1:1:size(testRss)
        tic
        availableCdr = createMask(testRss(i,:),coordinatesHeatMapMatrix,receiversList,rssThreasdhold,threasholdMatrix,0);
        auxTime = toc;
        if (~isempty(availableCdr))
            [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
            [prediction, time] = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
            predictions(i,:) = prediction;
            predictionTimes(i) = time + auxTime;
        else
            predictions(i,:) = [nan nan nan];
        end
    end
    [error]          = computePositioningError(predictions, testCdr);

    method1ErrorDistribution  = error.error2D;
    method1ComputationalTimes = predictionTimes;    
    disp(strcat(" Option 1 (Max RSS with no channels) ",num2str(results(mindIdx,1))," Time (ms): ",num2str(results(mindIdx,2)*1000), " Best RSS Threashold: ",num2str(bestThreashold)));

end

function [method2ErrorDistribution, method2ComputationalTimes, bestThreashold] = method2_rpRestrictionUsingAntennaAndChannelMaximum(db,receiversList,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss)
    

     [rssHeatMapMatrix, rssStdHeatMapMatrix, coordinatesHeatMapMatrix] = createHeatmaps(db,receiversList,1);

    % Threashold 
    results = zeros(length(rssThreasdholdList),2);

    for thIdx = 1:1:size(rssThreasdholdList,2)

        % Regions
        rssThreasdhold = rssThreasdholdList(thIdx);
        threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,1);
    
        % Positioning
        predictions     = zeros(size(testRss,1),3);
        predictionTimes = zeros(size(testRss,1),1);
        for i = 1:1:size(testRss)
            
            tic
            availableCdr = createMask(testRss(i,:),coordinatesHeatMapMatrix,receiversList,rssThreasdhold,threasholdMatrix,1);
            auxTime = toc;
            if (~isempty(availableCdr))
                [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                [prediction, time]     = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,min([1,3]),1,1,1);
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time + auxTime;
            else
                predictions(i,:) = [nan nan nan];
            end
        end

        % Metric
        [error]   = computePositioningError(predictions, testCdr);
        results(thIdx,1) = error.m2dErr;
        results(thIdx,2) = mean(predictionTimes(i,:));
    end

     % Best results
     mindIdx = find(min(results(:,1)) == results(:,1));
     bestThreashold = rssThreasdholdList(mindIdx);

     % Regions
     threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,bestThreashold,1);
    
     % Positioning
     predictions     = zeros(size(testRss,1),3);
     predictionTimes = zeros(size(testRss,1),1);
     for i = 1:1:size(testRss)
            
        tic
        availableCdr = createMask(testRss(i,:),coordinatesHeatMapMatrix,receiversList,rssThreasdhold,threasholdMatrix,1);
        auxTime = toc;
        if (~isempty(availableCdr))
            [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
            [prediction, time]     = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,min([1,3]),1,1,1);
            predictions(i,:)       = prediction;
            predictionTimes(i,:)   = time + auxTime;
        else
            predictions(i,:) = [nan nan nan];
        end
     end

     % Metric
     [error]   = computePositioningError(predictions, testCdr);
     method2ErrorDistribution  = error.error2D;
     method2ComputationalTimes = predictionTimes;   
     disp(strcat(" Option 2 (Max RSS with channels) ",num2str(results(mindIdx,1))," Time (ms): ",num2str(results(mindIdx,2)*1000), " Best RSS: ",num2str(bestThreashold)));
end

function threasholdMatrix = createRegionMatrix(rssHeatMapMatrix,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,withChannel)
%{
    Creates a matrix with the same size than the environment in which
    points that fullfill some conditions are true and all the others are
    zero.

    The matrix can be a 3 or 4 dimensions. The first two dimensiones are
    alays the y and x direction, the third may be the channel and the last
    is the transmitter.
%}
    xCoordinateList = unique(coordinatesHeatMapMatrix(:,:,1),'rows');
    yCoordinateList = unique(coordinatesHeatMapMatrix(:,:,2)','rows');
     transformationVectorY = [13:-1:1];

    if (withChannel == 0)
        threasholdMatrix = zeros(length(yCoordinateList),length(xCoordinateList),4);
        for recevierIdx  = 1:1:length(receiversList)
            for xIdx = 1:1:length(xCoordinateList)
                for yIdx = length(yCoordinateList):-1:1
                    threasholdMatrix(transformationVectorY(yIdx),xIdx,recevierIdx) = rssHeatMapMatrix(transformationVectorY(yIdx),xIdx,recevierIdx) > rssThreasdhold;
                end
            end
        end
    else
        threasholdMatrix = zeros(length(yCoordinateList),length(xCoordinateList),3,4);
        for recevierIdx = 1:1:length(receiversList)
            for chId = 37:1:39
                for xIdx = 1:1:length(xCoordinateList)
                    for yIdx = length(yCoordinateList):-1:1
                        threasholdMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) = rssHeatMapMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) > rssThreasdhold;
                    end
                end
            end
        end
    end

end

function availableCdr = createMask(testRss,coordinatesHeatMapMatrix,receiversList,rssThreasdhold,threasholdMatrix,withChannel)

    coordinatesY = unique(coordinatesHeatMapMatrix(:,:,2)','rows');
    coordinatesX = unique(coordinatesHeatMapMatrix(:,:,1),'rows');
    xCoordinates = coordinatesHeatMapMatrix(:,:,1);
    yCoordinates = coordinatesHeatMapMatrix(:,:,2);

    if (withChannel == 0)

        mask = ones(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for recevierIdx = 1:1:length(receiversList) 
            threasholdSearch(recevierIdx) = testRss(recevierIdx) > rssThreasdhold;
            if (threasholdSearch(recevierIdx) == 1)
                mask = mask.*threasholdMatrix(:,:,recevierIdx);
            end
        end
        availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
        
    else
        % With channels
        mask = ones(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for chId = 37:1:39
            for recevierIdx = 1:1:length(receiversList) 
                auxIdxMap = [ 1 4 7 10; 2 5 8 11; 3 6 9 12];
                auxIdx = auxIdxMap(chId-36,recevierIdx);
                threasholdSearch(auxIdx) = testRss(auxIdx) > rssThreasdhold;
                if (threasholdSearch(auxIdx))
                    mask = mask.*threasholdMatrix(:,:,chId-36,recevierIdx);
                end
            end
        end
        availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];

    end

end



%}

function D = interleaveCols(varargin)
% INTERLEAVECOLS Interleave columns from multiple matrices of same size.
%
%   D = interleaveCols(A, B, C, ...)
%       takes matrices A, B, C (all with same #rows, same #cols)
%       and interleaves their columns.
%
%   Example:
%       A = [1 2; 3 4];
%       B = [5 6; 7 8];
%       C = [9 10; 11 12];
%       D = interleaveCols(A, B, C)
%
%   % D =
%   %     1     5     9     2     6    10
%   %     3     7    11     4     8    12

    % Check input
    nArgs = nargin;
    if nArgs < 2
        error('Provide at least two matrices');
    end

    % Ensure sizes match
    [nRows, nCols] = size(varargin{1});
    for k = 2:nArgs
        if ~isequal(size(varargin{1}), size(varargin{k}))
            error('All input matrices must have same size.');
        end
    end

    % Build output
    D = zeros(nRows, nCols * nArgs);
    for col = 1:nCols
        idx = (col-1)*nArgs + (1:nArgs); % positions in output
        for k = 1:nArgs
            D(:, idx(k)) = varargin{k}(:, col);
        end
    end
end


function [predictions,predictionTimes,rssCriteria,nRp] = advanceCustomMethod(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss,rssCriteriaFunction,applyBeaconReduction,applyRegionModification)
    
    try
        receiversList = 1:1:4;
        % Paso 1: Genero el mapa RSS
        [rssHeatMapMatrix, ~, coordinatesHeatMapMatrix] = createHeatmaps(db,1);
    
        % Optimizo el resultado en función del Threashold
        results = zeros(length(rssThreasdholdList),3);
    
        % Realizo una búsqueda sistemática
        for thIdx = 1:1:size(rssThreasdholdList,2)
    
            % Regions
            rssThreasdhold = rssThreasdholdList(thIdx);
            rssCriteria    = @(x) rssCriteriaFunction(x,rssThreasdhold);
            booleanHeatmap = createBooleanHeatmap(rssHeatMapMatrix,coordinatesHeatMapMatrix,rssCriteria,1);
        
            % Positioning
            predictions     = zeros(size(testRss,1),3);
            predictionTimes = zeros(size(testRss,1),1);
            for i = 1:1:size(testRss)
                
                tic
                [availableCdr, mask,threasholdSearch] = combineBooleanMaps(testRss(i,:),coordinatesHeatMapMatrix,booleanHeatmap,rssCriteria,1,applyRegionModification,1);
                auxTime = toc;
                if (~isempty(availableCdr))
                    [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                    if (applyBeaconReduction == 1)

                        if (sum(threasholdSearch) == 0)
                            threasholdSearch = threasholdSearch == false;
                        end
                        prediction = wknnFingerprintingPositioning(testRss(i,threasholdSearch),trainingRss(ia,threasholdSearch),newTrainingCdr,1,1,1);
                        f = @() wknnFingerprintingPositioning(testRss(i,threasholdSearch),trainingRss(ia,threasholdSearch),newTrainingCdr,1,1,1);
                        time = timeit(f)*1000;
                    else
                        prediction    = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
                        f = @() wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
                        time = timeit(f)*1000;
                    end
                    predictions(i,:)       = prediction;
                    predictionTimes(i,:)   = time;% + auxTime; 
                else
                    prediction             = wknnFingerprintingPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1);
                    predictions(i,:)       = prediction;
                    predictionTimes(i,:)   = nan;% + auxTime; 
                end
            end
    
            % Metric
            [error]   = computePositioningError(predictions, testCdr);
            results(thIdx,1) = error.m2dErr;
            results(thIdx,2) = mean(predictionTimes(i,:));
        end
    
         normalizedTime = (results(:,2)-min(results(:,2)))/(max(results(:,2))-min(results(:,2)));
         normalizedAccuracy = (results(:,1)-min(results(:,1)))/(max(results(:,1))-min(results(:,1)));
         normalizedMetric = 0.6*normalizedAccuracy + 0.4*normalizedTime;
    
         % Best results
         mindIdx = find(min(normalizedMetric) == normalizedMetric);
         bestThreashold = rssThreasdholdList(mindIdx)-2;
         bestThreashold = min(bestThreashold);
         
         % Regions
         rssCriteria = @(x) rssCriteriaFunction(x,bestThreashold);
         booleanHeatmap = createBooleanHeatmap(rssHeatMapMatrix,coordinatesHeatMapMatrix,rssCriteria,1);
        
         % Positioning
         predictions     = zeros(size(testRss,1),3);
         predictionTimes = zeros(size(testRss,1),1);
         nRp = zeros(size(testRss,1),1);
         for i = 1:1:size(testRss)
                
            tic
            [availableCdr, ~,threasholdSearch] = combineBooleanMaps(testRss(i,:),coordinatesHeatMapMatrix,booleanHeatmap,rssCriteria,1,applyRegionModification,1);
            auxTime = toc*1000;
            nRp(i) = size(availableCdr,1);
            if (~isempty(availableCdr))
                [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                nRp(i) = size(newTrainingCdr,1);
                if (applyBeaconReduction == 1)
                    auxTestRss         = testRss(i,threasholdSearch);
                    auxTrainingRss     = trainingRss(ia,threasholdSearch);
                    prediction = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                    f = @() wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                    time = timeit(f)*1000;
                else
                    auxTestRss         = testRss(i,:);
                    auxTrainingRss     = trainingRss(ia,:);
                    prediction    = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                    f = @() wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                    time = timeit(f)*1000;
                end
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time;%+ auxTime;  
            else
                auxTestRss         = testRss(i,:);
                auxTrainingRss     = trainingRss;
                prediction     = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,trainingCdr,1,1,1);
                f = @() wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,trainingCdr,1,1,1);
                time = timeit(f)*1000;
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time; %auxTime;
            end
            % plotPositionProcess(coordinatesHeatMapMatrix,mask,predictions,testCdr,i,outputFolder);
         end
    
    catch ERROR
        showErrorMessage(ERROR)
    end
end


function [predictions,predictionTimes,nRp] = advanceCustomMethod_v2(db,trainingCdr,trainingRss,testCdr,testRss,probabilityData,applyBeaconReduction,mode)
    
    receiversList = 1:1:4;
    % Paso 1: Genero el mapa RSS
    [rssHeatMapMatrix, ~, coordinatesHeatMapMatrix] = createHeatmaps(db,1);

    % Optimizo el resultado en función del Threashold
    results = [];
    probabilityThreshold = [0.001:0.001:0.2];

    % Realizo una búsqueda sistemática
    for thIdx = 1:1:size(probabilityThreshold,2)

        % Positioning
        predictions     = zeros(size(testRss,1),3);
        predictionTimes = zeros(size(testRss,1),1);
        nRp = zeros(size(testRss,1),1);
        for i = 1:1:size(testRss)

            tic
            [availableCdr, ~ ,threasholdSearch] = selectProbablityPoints(testRss(i,:),coordinatesHeatMapMatrix,probabilityData,probabilityThreshold(thIdx),mode);
            auxTime = toc;
            if (~isempty(availableCdr))
                [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                nRp(i) = size(availableCdr,1);
                if (applyBeaconReduction == 1)
                    prediction     = wknnFingerprintingPositioning(testRss(i,threasholdSearch),trainingRss(ia,threasholdSearch),newTrainingCdr,1,1,1);
                    f = @() wknnFingerprintingPositioning(testRss(i,threasholdSearch),trainingRss(ia,threasholdSearch),newTrainingCdr,1,1,1);
                    time = timeit(f)*1000;
                else
                    prediction    = wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
                    f = @() wknnFingerprintingPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1);
                    time = timeit(f)*1000;
                end
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time;% + auxTime; 
            else
                [prediction, time]     = wknnFingerprintingPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1);
                predictions(i,:)       = prediction;
                nRp(i) = 130;
                predictionTimes(i,:)   = time;% + auxTime; 
            end
        end

        % Metric
        [error]   = computePositioningError(predictions, testCdr);
        results = [results; error.m2dErr mean(predictionTimes(i,:)) mean(nRp) probabilityThreshold(thIdx)];
    end
     
     normalizedTime = (results(:,2)-min(results(:,2)))/(max(results(:,2))-min(results(:,2)));
     normalizedAccuracy = (results(:,1)-min(results(:,1)))/(max(results(:,1))-min(results(:,1)));
     normalizedMetric = 0.6*normalizedAccuracy + 0.4*normalizedTime;

     % Best results
     mindIdx = find(min(normalizedMetric) == normalizedMetric);
     mindIdx = mindIdx(1);     
    
     % Positioning
     predictions     = zeros(size(testRss,1),3);
     predictionTimes = zeros(size(testRss,1),1);
     nRp = zeros(size(testRss,1),1);
     for i = 1:1:size(testRss) 
        tic
        [availableCdr, ~,threasholdSearch] = selectProbablityPoints(testRss(i,:),coordinatesHeatMapMatrix,probabilityData,probabilityThreshold(mindIdx),mode);
        auxTime = toc*1000;
        nRp(i) = size(availableCdr,1);
        if (~isempty(availableCdr))
            [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
            nRp(i) = size(newTrainingCdr,1);
            if (applyBeaconReduction == 1)
                auxTestRss         = testRss(i,threasholdSearch);
                auxTrainingRss     = trainingRss(ia,threasholdSearch);
                prediction = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                f = @() wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                time = timeit(f)*1000;
                disp("+")
            else
                auxTestRss         = testRss(i,:);
                auxTrainingRss     = trainingRss(ia,:);
                prediction    = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                f = @()wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,newTrainingCdr,1,1,1);
                time = timeit(f)*1000;
            end
            predictions(i,:)       = prediction;
            predictionTimes(i,:)   = time;%+ auxTime;  
        else
            auxTestRss         = testRss(i,:);
            auxTrainingRss     = trainingRss;
            prediction     = wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,trainingCdr,1,1,1);
            f = @() wknnFingerprintingPositioning(auxTestRss,auxTrainingRss,trainingCdr,1,1,1);
            time = timeit(f)*1000;
            predictions(i,:)       = prediction;
            predictionTimes(i,:)   = time; %auxTime;
        end
     end
end


function [rssHeatmapMatrix, rssStdHeatmapMatrix, coordinatesHeatmapMatrix, probabilityData, edges] = createHeatmaps(db,withChannelSeparation)
%{
    createHeatmaps
    input:
    -db: Database in the standard format.
    -withChannelSeparation: True, a new dimenssion is added to the output
    to differencitate between channels. False, channels are aggregated.

    output:
    If withChannelSeparation is true outputs are 10x13x3x4, where in order
    each dimenssions is the x coordinates, y coordinates, channel and
    antennas. If withChannelSeparation is false, the channel dimenssion
    does not exists (only 10 x 14 x 4). This does not apply to
    coordinatesHeatmapMatrix.
    
    - rssHeatmapMatrix: Average RSS.
    - rssHeatmapMatrix: Standard deviation of the RSS distributions
    - coordinatesHeatmapMatrix: Coordinates of the map as a 3d matrix of 10x13x2, first dimenssion contains the x coordinates for each point and the
        2 dimenssion contains the y coordinates.

    Fernando J. Aranda
    12/10/2024
%}

    receiversList   = unique(db.data.receiverId)';
    probabilityData = struct;

    minRss = min(db.data.rss_dBm);
    maxRss = max(db.data.rss_dBm);
    edges = minRss:1:maxRss;

    if (withChannelSeparation == 1)

        %% Restrictions based on channel RSS
        coordinatesX = unique(db.data.coordinates_m(:,1))';
        coordinatesY = unique(db.data.coordinates_m(:,2))';
        rssHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4);
        rssStdHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4);
        pdfMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4,size(edges,2)-1);
        cdfMatrix = zeros(length(coordinatesY),length(coordinatesX),3,4,size(edges,2)-1);
        transformationVectorY = [13:-1:1];
        coordinatesHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),2);
        for xIdx = 1:1:length(coordinatesX)
            for yIdx = length(coordinatesY):-1:1
                bool1 = boolean((db.data.coordinates_m(:,1) == coordinatesX(xIdx)).*(db.data.coordinates_m(:,2) == coordinatesY(yIdx)));
                for chId = 37:1:39
                    bool2 = boolean(db.data.bleFrequencyChannelId == chId);
                    for receiverIdx = 1:1:length(receiversList)
                        bool3 = boolean(db.data.anchorId == receiversList(receiverIdx));
                        rssHeatmapMatrix(transformationVectorY(yIdx),xIdx,chId-36,receiverIdx) = mean(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)));
                        rssStdHeatmapMatrix(transformationVectorY(yIdx),xIdx,chId-36,receiverIdx) = std(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)));
                       
                        [counts, edges] = histcounts(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)), edges);
                        binWidth = edges(2) - edges(1);
                        pdf = counts / (sum(counts) * binWidth);
                        pdfMatrix(transformationVectorY(yIdx),xIdx,chId-36,receiverIdx,:) =  pdf; 
                        cdfMatrix(transformationVectorY(yIdx),xIdx,chId-36,receiverIdx,:) =  computeCDF(pdf, edges);
                    end
                end
                coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,1) = coordinatesX(xIdx);
                coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,2) = coordinatesY(yIdx);
            end
        end
        probabilityData.pdfMatrix = pdfMatrix;
        probabilityData.cdfMatrix = cdfMatrix;
        probabilityData.edges     = edges;

    else

        coordinatesX = unique(db.data.coordinates_m(:,1))';
        coordinatesY = unique(db.data.coordinates_m(:,2))';
        rssHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),4);       
        rssStdHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),4);
        transformationVectorY = 13:-1:1; % The (0,0) point must bet in the botton left corner.
        receiversList = 1:1:4;
        coordinatesHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),2);
        for xIdx = 1:1:length(coordinatesX)
            for yIdx = length(coordinatesY):-1:1
                bool1 = boolean((db.data.coordinates_m(:,1) == coordinatesX(xIdx)).*(db.data.coordinates_m(:,2) == coordinatesY(yIdx)));
                for receiverIdx = 1:1:length(receiversList)
                    bool3 = boolean(db.data.anchorId == receiversList(receiverIdx));
                    rssHeatmapMatrix(transformationVectorY(yIdx),xIdx,receiverIdx)    = mean(db.data.rss_dBm(boolean(bool1.*bool3)));
                    rssStdHeatmapMatrix(transformationVectorY(yIdx),xIdx,receiverIdx) = std(db.data.rss_dBm(boolean(bool1.*bool3)));
                end
                coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,1) = coordinatesX(xIdx);
                coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,2) = coordinatesY(yIdx);
            end
        end

    end

end


function threasholdMatrix = createBooleanHeatmap(rssHeatmapMatrix,coordinatesHeatMapMatrix,rssCriteria,withChannelSeparation,applyRegionModification)
%{
    Creates a matrix with the same size than the environment in which
    points  the rssCriteria function return true.

    "rssCriteratia" must be an inline function defined outside.

    The matrix can be a 3 or 4 dimensions. The first two dimensiones are
    alays the y and x direction, the third may be the channel and the last
    is the transmitter.

    Input:
    - rssHeatmapMatrix: 10x13x3x4 or 10x13x4 (depending on the value of
    withChannelSeparation), with RSS value associated withe each
    coordinate.
    - coordinatesHeatMapMatrix: 10x13x2 coordinates with x coordinates in
    the 1 dimenssion and the y coordinates in the second dimenssion.
    - withChannelSeparation: Differiantes if channel separation wants to be
    taken into account.
    - applyRegionModification: If this option is equal to 1, the final are
    is trasnforme in order to be a single continous connected area.
    
    Output:
    - threasholdMatrix: 10x13 boolean matrix in which true elements are
    point in which the condition established  by @rssCriteria is fullfilled.

    Fernando J. Aranda 
    12/10/2024
%}
    xCoordinateList = unique(coordinatesHeatMapMatrix(:,:,1),'rows');
    yCoordinateList = unique(coordinatesHeatMapMatrix(:,:,2)','rows');
    transformationVectorY = [13:-1:1];
    receiversList = 1:4;

    if (withChannelSeparation == 0)
        threasholdMatrix = zeros(length(yCoordinateList),length(xCoordinateList),4);  
        for recevierIdx  = 1:1:4
            for xIdx = 1:1:length(xCoordinateList)
                for yIdx = length(yCoordinateList):-1:1
                    threasholdMatrix(transformationVectorY(yIdx),xIdx,recevierIdx) = rssCriteria(rssHeatmapMatrix(transformationVectorY(yIdx),xIdx,recevierIdx));
                end
            end
        end
    else
        threasholdMatrix = zeros(length(yCoordinateList),length(xCoordinateList),3,4);
        for recevierIdx = 1:1:length(receiversList)
            for chId = 37:1:39
                for xIdx = 1:1:length(xCoordinateList)
                    for yIdx = length(yCoordinateList):-1:1
                        threasholdMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx) = rssCriteria(rssHeatmapMatrix(transformationVectorY(yIdx),xIdx,chId-36,recevierIdx));
                    end
                end
            end
        end
    end

end

function [availableCdr, mask,threasholdSearch] = combineBooleanMaps(testRss,coordinatesHeatmapMatrix,booleanHeatmap,rssCriteria,withChannelSeparation,applyRegionModification,mode)
%{

    This function takes several booleanHeatMaps and combines them to reduce
    the RP search space

    mode = 1 -> Intersecction
    mode = 2 -> Union

    Fernando J. Aranda
    12/10/2024
%}

    coordinatesY = unique(coordinatesHeatmapMatrix(:,:,2)','rows');
    coordinatesX = unique(coordinatesHeatmapMatrix(:,:,1),'rows');
    xCoordinates = coordinatesHeatmapMatrix(:,:,1);
    yCoordinates = coordinatesHeatmapMatrix(:,:,2);
    receiversList = 1:1:4;
    aux = 0;

    if (withChannelSeparation == 0)
        mask = ones(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for recevierIdx = 1:1:length(receiversList) 
            threasholdSearch(recevierIdx) = testRss(recevierIdx) > rssThreasdhold;
            if (threasholdSearch(recevierIdx) == 1)
                mask = mask.*booleanHeatmap(:,:,recevierIdx);
            end
        end
        availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
    else
        mask1 = ones(length(coordinatesY),length(coordinatesX));
        mask2 = zeros(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for chId = 37:1:39
            for recevierIdx = 1:1:length(receiversList) 
                auxIdxMap = [ 1 4 7 10; 2 5 8 11; 3 6 9 12];
                auxIdx = auxIdxMap(chId-36,recevierIdx);
                threasholdSearch(auxIdx) = rssCriteria(testRss(auxIdx));
                if (threasholdSearch(auxIdx) == 1)
                    mask1 = mask1 .* booleanHeatmap(:,:,chId-36,recevierIdx);
                    mask2 = boolean(mask2) | boolean(booleanHeatmap(:,:,chId-36,recevierIdx));
                    aux = aux+1;
                end
            end
        end 
    end

    if (mode == 2)
        mask = mask2;
    else
        mask = mask1;
    end

    if (applyRegionModification == 1)
        if sum(mask == 1,'all') >0
            % Encontrar componentes conexos
            CC = bwconncomp(mask);
            % Obtener el tamaño de cada componente conexo
            numPixels = cellfun(@numel, CC.PixelIdxList);
            % Encontrar la región conexa más grande
            [~, idx] = max(numPixels);
            % Crear una matriz nueva para almacenar la región más grande
            largestRegion = false(size(mask));
            largestRegion(CC.PixelIdxList{idx}) = true;
            % Expandir la región conexa más grande (añadiendo un espacio alrededor)
            se = strel('square', 3); % Elemento estructurante para expansión (vecindad de 3x3)
            expandedRegion = imdilate(largestRegion, se);
            mask(expandedRegion)  = 1;
            mask(~expandedRegion) = 0;
        end
    end
   
    availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
    threasholdSearch = boolean(threasholdSearch);

end

function [availableCdr, mask,threasholdSearch] = selectProbablityPoints(testRss,coordinatesHeatmapMatrix,booleanHeatmap,rssCriteria,withChannelSeparation,applyRegionModification,mode)
%{
    This function takes several booleanHeatMaps and combines them to reduce
    the RP search space.
    mode = 1 -> Intersecction
    mode = 2 -> Union
    Fernando J. Aranda
    12/10/2024
%}

    coordinatesY = unique(coordinatesHeatmapMatrix(:,:,2)','rows');
    coordinatesX = unique(coordinatesHeatmapMatrix(:,:,1),'rows');
    xCoordinates = coordinatesHeatmapMatrix(:,:,1);
    yCoordinates = coordinatesHeatmapMatrix(:,:,2);
    receiversList = 1:1:4;
    aux = 0;

    if (withChannelSeparation == 0)
        mask = ones(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for recevierIdx = 1:1:length(receiversList) 
            threasholdSearch(recevierIdx) = testRss(recevierIdx) > rssThreasdhold;
            if (threasholdSearch(recevierIdx) == 1)
                mask = mask.*booleanHeatmap(:,:,recevierIdx);
            end
        end
        availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
    else
        mask1 = ones(length(coordinatesY),length(coordinatesX));
        mask2 = zeros(length(coordinatesY),length(coordinatesX));
        threasholdSearch = zeros(1,size(testRss,2));
        for chId = 37:1:39
            for recevierIdx = 1:1:length(receiversList) 
                auxIdxMap = [ 1 4 7 10; 2 5 8 11; 3 6 9 12];
                auxIdx = auxIdxMap(chId-36,recevierIdx);
                % threasholdSearch(auxIdx) = rssCriteria(testRss(auxIdx));
                threasholdSearch(auxIdx) = rssCriteria<testRss(auxIdx);
                if (threasholdSearch(auxIdx) == 1)
                    mask1 = mask1 .* booleanHeatmap(:,:,chId-36,recevierIdx);
                    mask2 = boolean(mask2) | boolean(booleanHeatmap(:,:,chId-36,recevierIdx));
                    aux = aux+1;
                end
            end
        end 
    end

    if (mode == 2)
        mask = mask2;
    else
        mask = mask1;
    end

    if (applyRegionModification == 1)
        if sum(mask == 1,'all') >0
            % Encontrar componentes conexos
            CC = bwconncomp(mask);
            % Obtener el tamaño de cada componente conexo
            numPixels = cellfun(@numel, CC.PixelIdxList);
            % Encontrar la región conexa más grande
            [~, idx] = max(numPixels);
            % Crear una matriz nueva para almacenar la región más grande
            largestRegion = false(size(mask));
            largestRegion(CC.PixelIdxList{idx}) = true;
            % Expandir la región conexa más grande (añadiendo un espacio alrededor)
            se = strel('square', 3); % Elemento estructurante para expansión (vecindad de 3x3)
            expandedRegion = imdilate(largestRegion, se);
            mask(expandedRegion)  = 1;
            mask(~expandedRegion) = 0;
        end
    end
   
    availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
    threasholdSearch = boolean(threasholdSearch);

end



function errorHeatmap = fromErrorDistributionToErrorHeatmap(error, cdrTest, coordinatesHeatMapMatrix)
 %{
    For a given error distribution, it creates the error heatmap. 
    Input: 
    - error: nx1 vector with the error distribution.
    - cdrTest: nx3 real coordinates associates with each error.
    - coordinatesHeatMapMatrix: Coordinates of the map as a 3d matrix of 10x13x2, first dimenssion contains the x coordinates for each point and the
        2 dimenssion contains the y coordinates.
    Output:
    - errorHeatmap: 10 x 13 matrix in wich each element is the error
        associated with that point.

    Fernando J. Aranda
    12/10/2024
 %}
    errorHeatmap = zeros(size(coordinatesHeatMapMatrix,1),size(coordinatesHeatMapMatrix,2));

    for i = 1:1:size(error)
        bool = boolean((cdrTest(i,1) == coordinatesHeatMapMatrix(:,:,1)) .* (cdrTest(i,2) == coordinatesHeatMapMatrix(:,:,2)));
        errorHeatmap(bool) = error(i);
    end

end

function [predictions,predictionTimes,rssCriteria] = method3_negativeThreshold(db,rssThreasdholdList,trainingCdr,trainingRss,testCdr,testRss)
    

    receiversList = 1:1:4;
    % Paso 1: Genero el mapa RSS
    [rssHeatMapMatrix, ~, coordinatesHeatMapMatrix] = createHeatmaps(db,1);

    % Optimizo el resultado en función del Threashold
    results = zeros(length(rssThreasdholdList),3);

    % Realizo una búsqueda sistemática
    for thIdx = 1:1:size(rssThreasdholdList,2)

        % Regions
        rssThreasdhold = rssThreasdholdList(thIdx);
        rssCriteria = @(x) x > rssThreasdhold;
        booleanHeatmap = createBooleanHeatmap(rssHeatMapMatrix,coordinatesHeatMapMatrix,rssCriteria,1);
    
        % Positioning
        predictions     = zeros(size(testRss,1),3);
        predictionTimes = zeros(size(testRss,1),1);
        for i = 1:1:size(testRss)
            
            tic
            [availableCdr, ~] = combineBooleanMaps(testRss(i,:),coordinatesHeatMapMatrix,booleanHeatmap,rssCriteria,booleanHeatmap);
            auxTime = toc;
            if (~isempty(availableCdr))
                [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
                [prediction, time]     = rssWknnBasedPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1,1);
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time + auxTime; 
            else
                [prediction, time]     = rssWknnBasedPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1,1);
                predictions(i,:)       = prediction;
                predictionTimes(i,:)   = time + auxTime; 
            end
        end

        % Metric
        [error]   = customError(predictions, testCdr);
        results(thIdx,1) = error.m2dErr;
        results(thIdx,2) = mean(predictionTimes(i,:));
    end

     normalizedTime = (results(:,2)-min(results(:,2)))/(max(results(:,2))-min(results(:,2)));
     normalizedAccuracy = (results(:,1)-min(results(:,1)))/(max(results(:,1))-min(results(:,1)));
     normalizedMetric = 0.6*normalizedAccuracy + 0.4*normalizedTime;

     % Best results
     mindIdx = find(min(normalizedMetric) == normalizedMetric);
     bestThreashold = rssThreasdholdList(mindIdx)-2;
     bestThreashold = min(bestThreashold);
     
     % Regions
     rssCriteria = @(x) x > bestThreashold;
     booleanHeatmap = createBooleanHeatmap(rssHeatMapMatrix,coordinatesHeatMapMatrix,rssCriteria,1);
    
     % Positioning
     predictions     = zeros(size(testRss,1),3);
     predictionTimes = zeros(size(testRss,1),1);
     for i = 1:1:size(testRss)
            
        tic
        [availableCdr, ~] = combineBooleanMaps(testRss(i,:),coordinatesHeatMapMatrix,booleanHeatmap,rssCriteria,booleanHeatmap);
        auxTime = toc;
        if (~isempty(availableCdr))
            [newTrainingCdr,ia,~] = intersect(trainingCdr,availableCdr,'rows');
            [prediction, time]     = rssWknnBasedPositioning(testRss(i,:),trainingRss(ia,:),newTrainingCdr,1,1,1,1);
            predictions(i,:)       = prediction;
            predictionTimes(i,:)   = time;%+ auxTime;  
        else
            [prediction, time]     = rssWknnBasedPositioning(testRss(i,:),trainingRss,trainingCdr,1,1,1,1);
            predictions(i,:)       = prediction;
            predictionTimes(i,:)   = time; %auxTime;
        end
        % plotPositionProcess(coordinatesHeatMapMatrix,mask,predictions,testCdr,i,outputFolder);
     end
end


function plotErrorHeatmap(coordinatesHeatmapMatrix,errorHeatMap,plotUtils)
%{
    Plots the error distribution as a heatmap.
    
    Input: 
        - coordinatesHeatMapMatrix: Coordinates of the map as a 3d matrix of 10x13x2, first dimenssion contains the x coordinates for each point andç
        the 2 dimenssion contains the y coordinates.
        - errorHeatmap: 10 x 13 matrix in wich each element is the error associated with that point.

    Fernando J. Aranda
    12/10/2024
%}
    xCoordinateList = unique(coordinatesHeatmapMatrix(:,:,1),'rows');
    yCoordinateList = unique(coordinatesHeatmapMatrix(:,:,2)','rows');

    fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
    image(xCoordinateList,yCoordinateList,errorHeatMap,'CDataMapping','scaled')
    c = colorbar;
    c.Label.String = 'Error (m)';
     
    %yticks(coordinatesY);
    %yticklabels(string(fliplr(coordinatesY)))
    ax = gca;
    ax.FontSize = plotUtils.bigFigure.ticsSize;

    xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
    ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
    title(plotUtils.plotName,'FontSize',20)
    print(fig,strcat(plotUtils.outputFolder,"/Heatmaps/Positioning_Errors/Heatmap_error_",plotUtils.plotName,".pdf"),'-dpdf');

end

function probabilityData = plotMeasurementProbability(db,plotUtils)
%{
    createHeatmaps
        
    This funciton creates the histogram for each beacon, channel, and point
    and creates a plot for it

    input:
    -db: Database in the standard format.
    -withChannelSeparation: True, a new dimenssion is added to the output
    to differencitate between channels. False, channels are aggregated

    Fernando J. Aranda
    13/10/2024
%}

    receiversList = unique(db.data.receiverId)';
    probabilityData = struct;

    minRss = min(db.data.rss_dBm);
    maxRss = max(db.data.rss_dBm);
    edges  = minRss:1:maxRss;
    binCenters = edges(1:end-1) + diff(edges)/2;

    %% Restrictions based on channel RSS
    coordinatesX = unique(db.data.coordinates_m(:,1))';
    coordinatesY = unique(db.data.coordinates_m(:,2))';
    transformationVectorY = 13:-1:1;
    coordinatesHeatmapMatrix = zeros(length(coordinatesY),length(coordinatesX),2);
    for xIdx = 1:1:length(coordinatesX)
        for yIdx = length(coordinatesY):-1:1
            bool1 = boolean((db.data.coordinates_m(:,1) == coordinatesX(xIdx)).*(db.data.coordinates_m(:,2) == coordinatesY(yIdx)));
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off');  
            for receiverIdx = 1:1:length(receiversList)
                bool3 = boolean(db.data.receiverId == receiversList(receiverIdx));
                subplot(2,2,receiverIdx);
                for chId = 37:1:39                  
                    bool2 = boolean(db.data.bleFrequencyChannelId == chId);
                    probabilityData.x(xIdx).y(yIdx).receiver(receiverIdx).channel(chId).rssDistribution = db.data.rss_dBm(boolean(bool1.*bool2.*bool3));
                    [counts, edges] = histcounts(db.data.rss_dBm(boolean(bool1.*bool2.*bool3)), minRss:1:maxRss);
                    binWidth = edges(2) - edges(1);
                    pdf = counts / (sum(counts) * binWidth);
                    probabilityData.x(xIdx).y(yIdx).receiver(receiverIdx).channel(chId).pdf =  pdf;
                    probabilityData.x(xIdx).y(yIdx).receiver(receiverIdx).channel(chId).edges =  edges;

                    plot(binCenters,pdf,'-','Color', plotUtils.colors(chId-36,:),'LineWidth',5);
                    hold on                
                end
                ax          = gca;
                ax.FontSize = plotUtils.bigFigure.ticsSize;
                xlabel("x (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                ylabel("y (m)",'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
                plotUtils.plotName = strcat("measurement_probability_x_",num2str(coordinatesX(xIdx)*100),"_y_",num2str(coordinatesY(yIdx)),"_beacon_",num2str(receiverIdx),".mat");
                aux = strcat("P",num2str(receiverIdx));
                title(aux,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.titleSize)
                % TODO add legend to the top and change x and y axis
                %legend({"Ch37","Ch38","Ch39"},'FontName','Times New Roman','FontSize',plotUtils.bigFigure.legendSize)
            end
            sgtitle(strcat("x: ",num2str(coordinatesX(xIdx))," y: ",num2str(coordinatesY(yIdx))),'FontName','Times New Roman','FontSize',plotUtils.bigFigure.labelSize);
            print(fig,strcat(plotUtils.outputFolder,"/",strcat("_x_",num2str(coordinatesX(xIdx)*100),"_y_",num2str(coordinatesY(yIdx)*100)),".pdf"),'-dpdf');
            coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,1) = coordinatesX(xIdx);
            coordinatesHeatmapMatrix(transformationVectorY(yIdx),xIdx,2) = coordinatesY(yIdx);
        end
    end


end

%{
function [availableCdr, mask,threasholdSearch] = selectProbablityPoints(testRss,coordinatesHeatmapMatrix,probabilityData,probabilityThreshold,mode)
%{
    This function takes several booleanHeatMaps and combines them to reduce
    the RP search space.
    mode = 1 -> Intersecction
    mode = 2 -> Union
    Fernando J. Aranda
    12/10/2024
%}

    coordinatesY = unique(coordinatesHeatmapMatrix(:,:,2)','rows');
    coordinatesX = unique(coordinatesHeatmapMatrix(:,:,1),'rows');
    xCoordinates = coordinatesHeatmapMatrix(:,:,1);
    yCoordinates = coordinatesHeatmapMatrix(:,:,2);
    receiversList = 1:1:4;

    mask1 = ones(length(coordinatesY),length(coordinatesX));
    mask2 = ones(length(coordinatesY),length(coordinatesX));
    cumulatibeProb = ones(length(coordinatesY),length(coordinatesX));

    threasholdSearch = zeros(1,size(testRss,2));

    for chId = 37:1:39
        for recevierIdx = 1:1:length(receiversList) 
            auxIdxMap = [ 1 4 7 10; 2 5 8 11; 3 6 9 12];
            auxIdx = auxIdxMap(chId-36,recevierIdx);
            
            aux = boolean(probabilityData.cdfMatrix(:,:,chId-36,recevierIdx,findBinIndex(probabilityData.edges, testRss(auxIdx))) > probabilityThreshold);
            mask1 = mask1.*aux;
            mask2 = mask2.*aux;
            cumulatibeProb = cumulatibeProb.*probabilityData.cdfMatrix(:,:,chId-36,recevierIdx,findBinIndex(probabilityData.edges, testRss(auxIdx)));
        end
    end 

    switch mode
        case 1
            mask = mask1;
        case 2
            mask = mask2;
        case 3
            mask = cumulatibeProb > probabilityThreshold;
    end

    availableCdr = [xCoordinates(mask == 1) yCoordinates(mask == 1) zeros(size(yCoordinates(mask == 1),1),1)];
    threasholdSearch = boolean(threasholdSearch);
end

%}