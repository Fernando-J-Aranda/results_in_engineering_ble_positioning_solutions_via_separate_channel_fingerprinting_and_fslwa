function db = basicStaticPositioningDatabaseAnalysis(db,advanceAnalysis)

    try
    
        plotUtils  = getPlotUtils();
        mkdir("results")
        outputPath = strcat("results\Basic_Analysis\",db.metadata.dbName);

        % Flags options
        if nargin  == 1
            flags.advanceAnalysis = false;
        else
            flags.advanceAnalysis = advanceAnalysis;
        end

        %--------------------------------------------------------------------------------------------------------------------
        %% 1 - Basic fingerprinting matrices
        %--------------------------------------------------------------------------------------------------------------------
        db.basicMatrixFormat = getFingerprintingMatricesFromStaticPositioningDb(db);
        resultsTable = [];
    
        % 2 - Basic Positioning (NN): Output table and CDFs
        fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off');
        disp("---------------------------------")
        disp("  Nearest Neighbors (Euclidean distance and no time windows)")
      
        for targetIdx = db.metadata.targetIds'
            try
                % NN positioning
                [predictedOutputs] = wknnFingerprintingPositioning(db.basicMatrixFormat.target(targetIdx).inputTest, ...
                                                                   db.basicMatrixFormat.target(targetIdx).inputTraining, ...
                                                                   db.basicMatrixFormat.target(targetIdx).outputTraining);
                % Compute error
                [error] = computePositioningError(predictedOutputs,  db.basicMatrixFormat.target(targetIdx).outputTest);

                disp(strcat("  Target: ",num2str(targetIdx)," -> ",num2str(error.m3dErr)," +- ",num2str(error.m3dStd)))
                resultsTable = [resultsTable; targetIdx error.m3dErr error.m3dStd error.p50 error.p90 error.p95 error.p99 error.succes];
            
                % CDF plot
                h(targetIdx) = cdfplot(error.error3D);
                set(h(targetIdx),'LineWidth',3,'Color',plotUtils.advancePalette(targetIdx,:),'LineStyle',plotUtils.lineStyles(2));
                hold on
            catch
                % CDF plot
                h(targetIdx) = cdfplot([0 0 0 ]);
                set(h(targetIdx),'LineWidth',3,'Color',plotUtils.advancePalette(targetIdx,:),'LineStyle',plotUtils.lineStyles(2));
                hold on
                resultsTable = [resultsTable; targetIdx nan nan nan nan nan nan nan];
            end   
        end

        % 3-Print CDF plot
        set(gca, 'FontSize', plotUtils.bigFigure.ticsSize);
        xlabel("Error (m)",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
        ylabel("CDF",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
        legend(h,db.metadata.targetNames,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.legendSize,'Interpreter','none','Numcolumns',length(db.metadata.targetNames),'Location',"southeast");
        title(db.metadata.dbName,'FontSize',plotUtils.bigFigure.titleSize,'FontName', 'Times New Roman','FontWeight','bold',Interpreter='none')
        mkdir(outputPath)
        print(fig,strcat(outputPath,"\NN_Positioning_CDF_Error_NoTimeWindows.pdf"),'-dpdf');
    
        % 4-Write in CSV format
        T = array2table(round(resultsTable,2));
        T.Properties.VariableNames = {'Target_ID', 'Mean_Error_m', 'Std_Error_m','50Pt_m','90Pt_m','95Pt_m','99Pt_m','Floor_detection_success'};
        T.Properties.RowNames = db.metadata.targetNames;
        writetable(T, strcat(outputPath,"\BasicAnalysisTable.csv"), 'Delimiter', ';');
        %--------------------------------------------------------------------------------------------------------------------


        %--------------------------------------------------------------------------------------------------------------------
        %% 2 Basic Fingerprinting (1 s)
        %--------------------------------------------------------------------------------------------------------------------
        if (flags.advanceAnalysis)
            disp("---------------------------------")
            disp("  Nearest Neighbors (Time window 1 s)")

            flags.applySimpleStructure = true;
            flags.timeWindow = 1;
            db.matrixDB_1s = getFingerprintingMatricesFromStaticPositioningDb(db, flags);

            % 2 - Basic Positioning (NN): Output table and CDFs
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
          
            for targetIdx = db.metadata.targetIds'
                % NN positioning
                [predictedOutputs] = wknnFingerprintingPositioning(db.matrixDB_1s.target(targetIdx).inputTest, ...
                                                                   db.matrixDB_1s.target(targetIdx).inputTraining, ...
                                                                   db.matrixDB_1s.target(targetIdx).outputTraining);
                [error] = computePositioningError(predictedOutputs,  db.matrixDB_1s.target(targetIdx).outputTest);
                disp(strcat("  Target: ",num2str(targetIdx)," -> ",num2str(error.m3dErr)," +- ",num2str(error.m3dStd)))
        
                % Error
                resultsTable = [resultsTable; targetIdx error.m3dErr error.m3dStd error.p50 error.p90 error.p95 error.p99 error.succes];
                
                % CDF plot
                h(targetIdx) = cdfplot(error.error3D);
                set(h(targetIdx),'LineWidth',3,'Color',plotUtils.advancePalette(targetIdx,:),'LineStyle',plotUtils.lineStyles(2));
                hold on
            end
        
            % 3-Print CDF plot
            set(gca, 'FontSize', plotUtils.bigFigure.ticsSize);
            xlabel("Error (m)",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
            ylabel("CDF",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
            legend(db.metadata.targetNames,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.legendSize,'Interpreter','none','Numcolumns',length(db.metadata.targetNames),'Location',"southeast");
            title(db.metadata.dbName,'FontSize',plotUtils.bigFigure.titleSize,'FontName', 'Times New Roman','FontWeight','bold','Interpreter','none')
            mkdir(outputPath)
            print(fig,strcat(outputPath,"\NN_Positioning_CDF_Error_1s_TimeWindow.pdf"),'-dpdf');
        
            % 4-Write in CSV format
            T = array2table(round(resultsTable,2));
            T.Properties.VariableNames = {'Target_ID', 'Mean_Error_m', 'Std_Error_m','50Pt_m','90Pt_m','95Pt_m','99Pt_m','Floor_detection_success'};
            % T.Properties.RowNames = db.metadata.targetNames;
            writetable(T, strcat(outputPath,"\BasicAnalysisTable_1s_TimeWindow.csv"), 'Delimiter', ';');
        end
        %--------------------------------------------------------------------------------------------------------------------
       
        %--------------------------------------------------------------------------------------------------------------------
        %% 4 Create matrices for all features + experimental distribution
        %--------------------------------------------------------------------------------------------------------------------
        if(flags.advanceAnalysis)
            flags.getAllMatrices               = true;
            flags.getExperimentalDistributions = true;
            flags.timeWindow                   = nan;
            flags.applySimpleStructure         = false;
            flags.histogramEdges               = min(db.data.rss_dBm)-1:1:max(db.data.rss_dBm)+1;
            flags.histogramProcessingTechnique = [1 1];
            db.stdMatrixFormat_allFeatures = getFingerprintingMatricesFromStaticPositioningDb(db, flags);
            testedFeatures    = ["Mean","Max","Median","Min"];
            testedFeaturesIds = [3 9 10];
            resultsTable      = [];

            disp("---------------------------------")
            disp("  Feature selection Analysis")

            for featureIdx = 1:1:3

                % 2 - Basic Positioning (NN): Output table and CDFs
                fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 

              
                for targetIdx = db.metadata.targetIds'
                    % NN positioning
                    [predictedOutputs] = wknnFingerprintingPositioning(db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(3).featureMatrix(:,:,testedFeaturesIds(featureIdx)), ...
                                                                       db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(1).featureMatrix(:,:,testedFeaturesIds(featureIdx)), ...
                                                                       db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(1).referenceMatrix(:,1:3));
                    [error] = computePositioningError(predictedOutputs,db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(3).referenceMatrix(:,1:3));
                    disp(strcat("  -Feature: ",testedFeatures(featureIdx), " RSS - Target: ",num2str(targetIdx)," -> ",num2str(error.m3dErr)," +- ",num2str(error.m3dStd)))
            
                    % Error
                    resultsTable = [resultsTable; featureIdx targetIdx error.m3dErr error.m3dStd error.p50 error.p90 error.p95 error.p99 error.succes];
                    
                    % CDF plot
                    h(targetIdx) = cdfplot(error.error3D);
                    set(h(targetIdx),'LineWidth',3,'Color',plotUtils.advancePalette(targetIdx,:),'LineStyle',plotUtils.lineStyles(featureIdx));
                    hold on;
                end
            
                % 3-Print CDF plot
                set(gca, 'FontSize', plotUtils.bigFigure.ticsSize);
                xlabel("Error (m)",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
                ylabel("CDF",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
                legend(db.metadata.targetNames,'FontName','Times New Roman','FontSize',plotUtils.bigFigure.legendSize,'Interpreter','none','Numcolumns',length(db.metadata.targetNames),'Location',"southeast");
                title(db.metadata.dbName,'FontSize',plotUtils.bigFigure.titleSize,'FontName', 'Times New Roman','FontWeight','bold','Interpreter','none')
                mkdir(outputPath)
                print(fig,strcat(outputPath,"\Feature_",testedFeatures(featureIdx),"_NN_Positioning_CDF_Error_1s_TimeWindow.pdf"),'-dpdf');
        
            end

            % 4-Write in CSV format
            T = array2table(round(resultsTable,2));
            T.Properties.VariableNames = {'Feature_ID','Target_ID', 'Mean_Error_m', 'Std_Error_m','50Pt_m','90Pt_m','95Pt_m','99Pt_m','Floor_detection_success'};
            % T.Properties.RowNames = db.metadata.targetNames;
            writetable(T, strcat(outputPath,"\FeatureSelectionBasicAnalysisTable_1s_TimeWindow.csv"), 'Delimiter', ';');

            disp("---------------------------------")
            disp("  Probabilistic approach (Max prob - RP)")
            
            db.measurementDataStructure = getFingerprintingMatricesFromStaticPositioningDb(db, flags);

            for targetIdx = db.metadata.targetIds'

                [posEstimations] = estimatePositionUsingHistogramProbability(db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(1).histogramMatrix, ...
                                                                             db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(1).referenceMatrix(:,1:3), ...
                                                                             db.stdMatrixFormat_allFeatures.histogramEdges, ...
                                                                             db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(3).featureMatrix(:,:,1), ...
                                                                             1);
                [error]          = computePositioningError(posEstimations,  db.stdMatrixFormat_allFeatures.target(targetIdx).dbType(3).referenceMatrix(:,1:3));
                disp(strcat("  Target: ",num2str(targetIdx)," -> ",num2str(error.m3dErr)," +- ",num2str(error.m3dStd)))

            end
        end
        %--------------------------------------------------------------------------------------------------------------------


        %--------------------------------------------------------------------------------------------------------------------
        %% Plot Environment
        %--------------------------------------------------------------------------------------------------------------------
        if ( flags.advanceAnalysis) 
            fig = figure('PaperUnits','centimeters','PaperSize',[40,30],'PaperPosition',[0 0 40 30],'visible','off'); 
            % Training points
            boolTraining     = boolean(db.data.dataSplitType == 1);
            trainingPoints   = unique(db.data.coordinates_m(boolTraining,:),'rows');
            plot(trainingPoints(:,1),trainingPoints(:,2),plotUtils.markers(3),'MarkerSize',5,'Color',plotUtils.advancePalette(1,:));
            hold on
            % Validation points
            boolValidation   = boolean(db.data.dataSplitType == 2);
            validationPoints = unique(db.data.coordinates_m(boolValidation,:),'rows');
            plot(validationPoints(:,1),validationPoints(:,2),plotUtils.markers(2),'MarkerSize',5,'Color',plotUtils.advancePalette(2,:)); 
            % Testing points
            hold on
            boolTesting      = boolean(db.data.dataSplitType == 3);
            testingPoints    = unique(db.data.coordinates_m(boolTesting,:),'rows');
            plot(testingPoints(:,1),testingPoints(:,2),plotUtils.markers(1),'MarkerSize',5,'Color',plotUtils.advancePalette(3,:));
        
            hold on
            set(gca, 'FontSize', plotUtils.bigFigure.ticsSize);
            xlabel("x (m)",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
            ylabel("y (m)",'FontSize',plotUtils.bigFigure.labelSize,'FontName', 'Times New Roman','FontWeight','bold')
            
            h(1) = plot(nan,nan,plotUtils.markers(3),'MarkerSize',5,'Color',plotUtils.advancePalette(1,:));
            h(2) = plot(nan,nan,plotUtils.markers(2),'MarkerSize',5,'Color',plotUtils.advancePalette(2,:));
            h(3) = plot(nan,nan,plotUtils.markers(1),'MarkerSize',5,'Color',plotUtils.advancePalette(3,:));
        
            legend(h,{'Training','Validation','Testing'},'FontName','Times New Roman','FontSize',plotUtils.bigFigure.legendSize,'Interpreter','none','Numcolumns',3,'Location',"northoutside");
            title(db.metadata.dbName,'FontSize',plotUtils.bigFigure.titleSize,'FontName', 'Times New Roman','FontWeight','bold',Interpreter='none')
            print(fig,strcat(outputPath,"\Positioning_environment.pdf"),'-dpdf');
        end
        %--------------------------------------------------------------------------------------------------------------------

    catch ERROR
        showErrorMessage(ERROR);
    end
 
end