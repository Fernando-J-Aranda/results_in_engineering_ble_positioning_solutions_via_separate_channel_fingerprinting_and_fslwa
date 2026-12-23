function robustness = runStatisticalRobustness(analysisNoFurniture, resultsFolder)
%RUNSTATISTICALROBUSTNESS Tables 5 and 6 for the BLE positioning manuscript.
% Call after the original Section 3 (Table 4). No positioning model is retrained.
% Requires Statistics and Machine Learning Toolbox. M5 uses fminsearch (base MATLAB).
% M0 is reused; M1-M4,M6-M9 and Table 6 use fitlme / REML / effects coding.
% M5: direct Gaussian REML, configuration-specific residual variances, with
% expected-information Satterthwaite approximation for single contrasts.
% All CIs are pointwise 95%; Holm across 3 contrasts per model or 12 in Table 6.

    if ~isfolder(resultsFolder), mkdir(resultsFolder); end
    % The MAIN script disables warnings. Restore them here, then restore state on exit.
    oldWarnings = warning;
    warningCleanup = onCleanup(@() warning(oldWarnings)); %#ok<NASGU>
    warning('on','all');

    %% 3.5.1) Verify observation structure and create grouping identifiers
    T = analysisNoFurniture.data;
    M0 = analysisNoFurniture.model;
    delta0 = analysisNoFurniture.logErrorOffset;
    assert(abs(delta0-0.01)<1e-12,'Expected reference offset of 0.01 m.');
    assert(strcmpi(M0.FitMethod,'REML'),'Reference model must use REML.');
    assert(M0.NumObservations==height(T),'Reference model excluded observations.');
    assert(all(isfinite(T.error) & T.error>=0),'Invalid positioning errors.');
    assert(all(abs(T.logError-log(T.error+delta0))<1e-12),'Reference log-error mismatch.');

    configs = ["FSLWA-UC";"Monopoles-SC";"Monopoles-UC";"FSLWA-SC"];
    algs = ["Wk-NN";"SVR";"NNet";"GRP"];
    T.configuration = categorical(string(T.configuration));
    T.sessionID = removecats(T.campaignID);
    % sampleID identifies the original aligned test-fingerprint row across all 16 cells.
    T.acquisitionID = removecats(T.sampleID);
    T.sessionConfigID = categorical(findgroups(T.sessionID,T.configuration));
    days = sort(unique(str2double(string(T.sessionID))));
    assert(isequal(days(:),[1;8;15;22;29;51;86;94]),'Unexpected sessions.');
    A = unique(T(:,{'acquisitionID','positionID','sessionID'}));
    assert(height(A)==numel(unique(T.acquisitionID)),'Acquisition maps to multiple positions/sessions.');
    assert(height(unique(A(:,{'positionID','sessionID'})))==height(A), ...
        'More than one acquisition per position/session; review the planned balanced design.');
    assert(height(A)==1040 && numel(unique(T.positionID))==130,'Unexpected acquisition or position count.');
    assert(height(T)==16640,'Unexpected observation count.');
    assert(all(ismember(string(T.configuration),configs)) && all(ismember(string(T.algorithm),algs)), ...
        'Unexpected algorithm/configuration labels.');
    K = T(:,{'acquisitionID','algorithm','configuration'});
    assert(height(unique(K))==height(T),'Duplicate acquisition/algorithm/configuration.');
    nPerAcq = splitapply(@numel,T.error,findgroups(T.acquisitionID));
    assert(all(nPerAcq==16),'Incomplete acquisition cells.');
    % Count observations and exact zeros directly (not from degrees of freedom).
    counts = groupsummary(T,{'sessionID','algorithm','configuration'});
    assert(height(counts)==128 && all(counts.GroupCount==130),'Unbalanced session cells.');
    writetable(counts,fullfile(resultsFolder,'robustness_observationCounts.csv'));
    [g,a,c] = findgroups(T.algorithm,T.configuration);
    n = splitapply(@numel,T.error,g);
    z = splitapply(@(v)sum(v==0),T.error,g);
    zerosTable = table(a,c,n,z,100*z./n,'VariableNames', ...
        {'Algorithm','Configuration','N','ExactZeros','ZeroPercent'});
    writetable(zerosTable,fullfile(resultsFolder,'robustness_exactZeros.csv'));
    [g,a] = findgroups(T.algorithm);
    n = splitapply(@numel,T.error,g); z = splitapply(@(v)sum(v==0),T.error,g);
    zerosByAlgorithm = table(a,n,z,100*z./n,'VariableNames', ...
        {'Algorithm','N','ExactZeros','ZeroPercent'});
    writetable(zerosByAlgorithm,fullfile(resultsFolder,'robustness_exactZerosByAlgorithm.csv'));
    fprintf('\n%d observations, %d positions, %d acquisitions, %d sessions.\n', ...
        height(T),numel(unique(T.positionID)),height(A),numel(days));
    zeroSummary = table(height(T),sum(T.error==0),100*mean(T.error==0), ...
        'VariableNames',{'N','ExactZeros','ZeroPercent'});
    writetable(zeroSummary,fullfile(resultsFolder,'robustness_exactZerosOverall.csv'));
    fprintf('Exact zero errors: %d (%.6f%%).\n',sum(T.error==0),100*mean(T.error==0));

    %% 3.5.2) Table 5: Sensitivity of the three pooled planned contrasts
    base = "logError ~ antenna*channelMode + algorithm + (1|positionID)";
    formulas = [base; ...
        base+" + (1|sessionID)"; ...
        base+" + (1|acquisitionID)"; ...
        base+" + (1|sessionID) + (1|acquisitionID)"; ...
        base+" + (1|sessionID) + (1|acquisitionID) + (1|sessionConfigID)"; ...
        base; base; base; base; base];
    names = ["M0: position RI, delta = 0.01 m";"M1: M0 + session RI"; ...
        "M2: M0 + acquisition RI";"M3: M0 + session and acquisition RIs"; ...
        "M4: M3 + configuration-by-session RI";"M5: M0 + configuration-specific residual variances"; ...
        "M6: delta = 0.001 m";"M7: delta = 0.05 m";"M8: delta = 0.1 m";"M9: M0 without day 94"];
    ids = "M"+string((0:9)');
    offsets = [repmat(delta0,6,1);0.001;0.05;0.1;delta0];
    models = cell(10,1); contrastCells = cell(10,1); varianceCells = cell(10,1);
    fitStatus = strings(10,1); fitLog = strings(10,1); aic = nan(10,1);
    nObs = nan(10,1); nearBoundary = false(10,1);
    opt = statset('LinearMixedModel');
    opt.MaxIter = 10000; opt.TolFun = 1e-6; opt.TolX = 1e-12;
    for i = 1:10
        fprintf('\nFitting %s ...\n',char(names(i)));
        U = T;
        if i==10
            U = T(string(T.sessionID)~="94",:);
            U.sessionID = removecats(U.sessionID);
            U.acquisitionID = removecats(U.acquisitionID);
            U.sessionConfigID = removecats(U.sessionConfigID);
            assert(height(U)==14560,'Unexpected day-94 exclusion count.');
        end
        U.logError = log(U.error+offsets(i));
        nObs(i) = height(U);
        try
            if i==6
                % Direct REML for M5; ordinary fitlme has no free varIdent option.
                [m,C,vc,aic(i),fitLog(i),nearBoundary(i)] = localHeteroREML(U,M0,configs,algs);
            else
                if i==1
                    m = M0;
                    % Refit the statistical model solely to check warnings/Hessian.
                    % Keep the original M0 estimates for exact agreement with Table 4.
                    [checkM0,fitLog(i)] = localFit(U,formulas(i),opt);
                    assert(isequal(string(checkM0.CoefficientNames),string(M0.CoefficientNames)), ...
                        'M0 check changed coefficient order.');
                    assert(norm(fixedEffects(checkM0)-fixedEffects(M0),inf)<1e-5 && ...
                        abs(checkM0.LogLikelihood-M0.LogLikelihood)<1e-3, ...
                        'M0 diagnostic refit does not reproduce the original fit.');
                    fitLog(i) = "Reference diagnostic refit matches original. "+fitLog(i);
                else
                    [m,fitLog(i)] = localFit(U,formulas(i),opt);
                end
                assert(m.NumObservations==height(U),'Model unexpectedly excluded observations.');
                C = localContrasts(m,U,configs,algs,false);
                [vc,nearBoundary(i)] = localVarianceTable(m);
                if i<=6, aic(i) = m.ModelCriterion.AIC; end
                if i==1
                    % Check the new contrast helper reproduces the previous Table 4.
                    [ok,idx] = ismember(C.configuration,string(analysisNoFurniture.contrasts.configuration));
                    assert(all(ok),'M0 contrast labels differ.');
                    assert(max(abs(C.ratio-analysisNoFurniture.contrasts.ratio(idx)))<1e-8, ...
                        'M0 ratios do not reproduce the original analysis.');
                    assert(max(abs(C.ratioLower-analysisNoFurniture.contrasts.ratioLower(idx)))<1e-8 && ...
                        max(abs(C.ratioUpper-analysisNoFurniture.contrasts.ratioUpper(idx)))<1e-8, ...
                        'M0 confidence intervals do not reproduce the original analysis.');
                end
            end
            models{i} = m;
            C.holmP = localHolm(C.rawP);
            C.Model = repmat(ids(i),height(C),1);
            C.Offset_m = repmat(offsets(i),height(C),1);
            C.N = repmat(nObs(i),height(C),1);
            contrastCells{i} = C;
            vc.Model = repmat(ids(i),height(vc),1);
            varianceCells{i} = vc;
            if nearBoundary(i) || contains(lower(fitLog(i)),"warning")
                fitStatus(i) = "Review fit";
            elseif i==1
                fitStatus(i) = "Reference checked and reused";
            else
                fitStatus(i) = "Returned; no captured warning";
            end
        catch ME
            fitStatus(i) = "FAILED";
            fitLog(i) = fitLog(i)+newline+string(getReport(ME,'basic','hyperlinks','off'));
            aic(i) = NaN;
            contrastCells{i} = localMissingContrasts(ids(i),offsets(i),nObs(i),configs);
            fprintf(2,'%s failed: %s\n',char(ids(i)),ME.message);
            if i==1, rethrow(ME); end
        end
    end
    table5Long = vertcat(contrastCells{:});
    table5Status = table(ids,names,formulas,offsets,nObs,aic,fitStatus,nearBoundary,fitLog, ...
        'VariableNames',{'Model','Description','Formula','Offset_m','N','AIC','Status','NearBoundary','FitLog'});
    table5Status.Formula(6) = base+"; residual variance depends on configuration (direct REML)";
    table5Text = repmat("--",10,4);
    for i=1:10
        C = contrastCells{i};
        for j=1:3
            if isfinite(C.ratio(j))
                table5Text(i,j) = compose('%.3f (%.3f--%.3f)',C.ratio(j),C.ratioLower(j),C.ratioUpper(j));
            end
        end
        if isfinite(aic(i)), table5Text(i,4)=compose('%.2f',aic(i)); end
        if fitStatus(i)=="Review fit", names(i)=names(i)+" [review]"; end
        if fitStatus(i)=="FAILED", names(i)=names(i)+" [failed]"; end
    end
    table5 = table(names,table5Text(:,1),table5Text(:,2),table5Text(:,3),aic, ...
        'VariableNames',{'Model','FSLWA_UC','Monopoles_SC','Monopoles_UC','AIC'});
    disp(table5); disp(table5Status(:,{'Model','Status','NearBoundary'}));
    writetable(table5,fullfile(resultsFolder,'robustness.csv'));
    writetable(table5Long,fullfile(resultsFolder,'robustness_details.csv'));
    writetable(table5Status,fullfile(resultsFolder,'fitStatus.csv'));
    good = ~cellfun(@isempty,varianceCells);
    varianceComponents = vertcat(varianceCells{good});
    writetable(varianceComponents,fullfile(resultsFolder,'varianceComponents.csv'));
    dt = struct('rowNames',names,'columnNames',["Model","FSLWA-UC","Monopoles-SC","Monopoles-UC","AIC"], ...
        'dataMatrix',table5Text,'outputPath',fullfile(resultsFolder,'table6_robustness.tex'), ...
        'tableCaption',['Sensitivity of planned contrasts to covariance structure, logarithmic offset, and inclusion of day 94. ' ...
        'Entries are ratios $R$ (pointwise 95\% CI), with FSLWA-SC as reference. RI: random intercept. ' ...
        'M4 uses independent configuration-by-session effects with a common variance. ' ...
        'M5 uses direct REML and expected-information Satterthwaite degrees of freedom. ' ...
        'AIC is comparable only for M0--M5. Review and failed fits must be assessed before interpretation.'], ...
        'tableLabel','table6_robustness');
    dt.textColor = "red"; % For article revision
    localWriteMixedLatexTable(dt);
    

    %% 3.5.3) Table 6: Allow configuration effects to differ by algorithm
    % Equivalent mean structure to algorithm*antenna*channelMode (16 cell means).
    % Keep the M0 position random intercept and delta; adjust across all 12 tests.
    table6Model = []; table6Long = table(); table6 = table();
    table6Log = ""; table6Status = "FAILED";
    try
        [table6Model,table6Log] = localFit(T, "logError ~ algorithm*configuration + (1|positionID)",opt);
        assert(table6Model.NumObservations==height(T),'Table 6 model excluded observations.');
        table6Long = localContrasts(table6Model,T,configs,algs,true);
        table6Long.holmP = localHolm(table6Long.rawP); % One family of 12, not four families of 3.
        [~,b6] = localVarianceTable(table6Model);
        if b6 || contains(lower(table6Log),"warning")
            table6Status = "Review fit";
        else
            table6Status = "Returned; no captured warning";
        end
        text6 = strings(4,3);
        for k=1:4
            for j=1:3
                r = table6Long((k-1)*3+j,:);
                text6(k,j) = compose('%.3f (%.3f--%.3f); %s', ...
                    r.ratio,r.ratioLower,r.ratioUpper,string(localFormatP(r.holmP)));
            end
        end
        table6 = table(algs,text6(:,1),text6(:,2),text6(:,3),'VariableNames', ...
            {'Algorithm','FSLWA_UC','Monopoles_SC','Monopoles_UC'});
        disp(table6);
        writetable(table6,fullfile(resultsFolder,'algorithmContrasts.csv'));
        writetable(table6Long,fullfile(resultsFolder,'algorithmContrasts_details.csv'));
        dt = struct('rowNames',algs,'columnNames',["Algorithm","FSLWA-UC","Monopoles-SC","Monopoles-UC"], ...
            'dataMatrix',text6,'outputPath',fullfile(resultsFolder,'table7_algorithmContrasts.tex'), ...
            'tableCaption',['Algorithm-specific planned contrasts against FSLWA-SC: ratio $R$ (pointwise 95\% CI) ' ...
            'and $p$-value with Holm adjustment over all 12 contrasts. Position random intercept; ' ...
            'logarithmic offset 0.01 m.'], 'tableLabel','table7_algorithmContrasts');
        dt.textColor = "red"; 
        localWriteMixedLatexTable(dt);
        % Optional omnibus test of configuration-by-algorithm interaction.
        a6 = anova(table6Model,'DFMethod','satterthwaite');
        disp(a6);
        if ~istable(a6), a6 = dataset2table(a6); end
        writetable(a6,fullfile(resultsFolder,'algorithmInteraction_ANOVA.csv'));
    catch ME
        table6Log = table6Log+newline+string(getReport(ME,'basic','hyperlinks','off'));
        fprintf(2,'Table 6 issue: %s\n',ME.message);
        table6Status = "FAILED or incomplete";
    end
    writetable(table(table6Status,table6Log),fullfile(resultsFolder,'fitStatus.csv'));

    %% 3.5.4) Summary statistics and Figure A1
    % Compute model-to-model changes; do not silently discard failed or flagged fits.
    [~,refidx] = ismember(table5Long.configuration,contrastCells{1}.configuration);
    refReduction = contrastCells{1}.reductionPercent(refidx);
    table5Long.changeFromM0_pp = table5Long.reductionPercent-refReduction;
    writetable(table5Long,fullfile(resultsFolder,'robustness_details.csv'));
    ratioMin = nan(3,1); ratioMax = nan(3,1); maxChange_pp = nan(3,1);
    allFavor = false(3,1); allHolmSignificant = false(3,1); allUsable = false(3,1);
    for j=1:3
        C = table5Long(table5Long.configuration==configs(j),:);
        valid = isfinite(C.ratio) & isfinite(C.holmP);
        if any(valid)
            ratioMin(j)=min(C.ratio(valid)); ratioMax(j)=max(C.ratio(valid));
            maxChange_pp(j)=max(abs(C.changeFromM0_pp(valid)));
        end
        allFavor(j)=all(valid) && all(C.ratio>1);
        allHolmSignificant(j)=all(valid) && all(C.holmP<0.05);
        allUsable(j)=all(valid) && ~any(fitStatus=="FAILED" | fitStatus=="Review fit");
    end
    summary = table(configs(1:3),ratioMin,ratioMax,maxChange_pp,allFavor,allHolmSignificant,allUsable, ...
        'VariableNames',{'Configuration','RatioMinReturned','RatioMaxReturned','MaxChangeFromM0_pp', ...
        'AllModelsFavorReference','AllHolmSignificant','AllFitsWithoutFlag'});
    disp(summary);
    writetable(summary,fullfile(resultsFolder,'robustness_summary.csv'));
    fprintf('Ranges include returned fits; inspect status before making claims.\n');

    try
        fittedY = fitted(M0,'Conditional',true);
        residualY = T.logError-fittedY;
        u = randomEffects(M0);
        fig = figure('Color','w','Position',[100 100 1200 370],'Visible','off');
        tiledlayout(1,3,'Padding','compact','TileSpacing','compact');
        nexttile; scatter(fittedY,residualY,5,'filled'); yline(0,'k--'); grid on;
        xlabel('Conditional fitted log-error'); ylabel('Conditional residual'); title('(a) Residuals vs fitted');
        nexttile; qqplot(residualY); title('(b) Residual Q-Q'); grid on;
        nexttile; qqplot(u); title('(c) Position random-intercept Q-Q'); grid on;
        exportgraphics(fig,fullfile(resultsFolder,'figureA1_modelDiagnostics.pdf'),'ContentType','vector');
        close(fig);
        diagTable = table(T.configuration,T.algorithm,T.sessionID,residualY, ...
            'VariableNames',{'Configuration','Algorithm','Session','Residual'});
        diagSummary = groupsummary(diagTable,'Configuration',{'mean','std'},'Residual');
        writetable(diagSummary,fullfile(resultsFolder,'robustness_residualsByConfiguration.csv'));
    catch ME
        warning('Robustness:Diagnostics','Diagnostic export failed: %s',ME.message);
    end

    robustness = struct('table5',table5,'table5Details',table5Long,'fitStatus',table5Status, ...
        'varianceComponents',varianceComponents,'models',{models},'table6',table6, ...
        'table6Details',table6Long,'table6Model',table6Model,'table6Status',table6Status, ...
        'zerosTable',zerosTable,'zerosByAlgorithm',zerosByAlgorithm,'zeroSummary',zeroSummary,'summary',summary);
    % Saved model objects can be large; CSVs and LaTeX files are generated independently.
end

%% Fit a native LME and capture optimization warnings (not a proof of convergence).
function [m,logText] = localFit(T,formula,opt)
%LOCALFIT Fit the REML linear mixed-effects model with effects coding and quasi-Newton options.
%   logText holds the captured console output and any warning raised during the fit.
    lastwarn('');
    captured = evalc(['m = fitlme(T,char(formula),''FitMethod'',''REML'',' ...
        '''DummyVarCoding'',''effects'',''Optimizer'',''quasinewton'',' ...
        '''OptimizerOptions'',opt,''CheckHessian'',true);']);
    [msg,wid] = lastwarn;
    logText = string(captured);
    if ~isempty(msg), logText = logText+newline+"Warning ["+string(wid)+"] "+string(msg); end
end

%% Build design rows from the fitted model itself, not hardcoded coefficient positions.
function H = localContrastDesign(X,T,configs,algs,byAlgorithm)
%LOCALCONTRASTDESIGN Build the contrast matrix H from the fitted fixed-effects design X.
%   Configuration 4 is the reference: each row compares configurations 1-3 with it.
%   byAlgorithm = true gives 12 rows (per algorithm); false gives 3 pooled rows.
    assert(size(X,1)==height(T),'Design and data rows differ.');
    rows = zeros(4,4,size(X,2));
    for c=1:4
        for k=1:4
            b = string(T.configuration)==configs(c) & string(T.algorithm)==algs(k);
            r = unique(full(X(b,:)),'rows');
            assert(size(r,1)==1,'Expected a unique design row for each configuration/algorithm cell.');
            rows(c,k,:) = reshape(r,1,1,[]);
        end
    end
    if byAlgorithm
        H = zeros(12,size(X,2));
        for k=1:4
            for c=1:3
                H((k-1)*3+c,:) = reshape(rows(c,k,:)-rows(4,k,:),1,[]);
            end
        end
    else
        H = zeros(3,size(X,2));
        for c=1:3
            H(c,:) = reshape(mean(rows(c,:,:)-rows(4,:,:),2),1,[]);
        end
    end
end

function C = localContrasts(m,T,configs,algs,byAlgorithm)
%LOCALCONTRASTS Estimate the planned log-ratio contrasts with Satterthwaite degrees of freedom.
%   Returns a table produced by localContrastTable.
    H = localContrastDesign(designMatrix(m,'Fixed'),T,configs,algs,byAlgorithm);
    b = fixedEffects(m); V = m.CoefficientCovariance;
    d = H*b; se = sqrt(diag(H*V*H'));
    p = nan(size(d)); df = p;
    for j=1:numel(d)
        [p(j),~,q,df(j)] = coefTest(m,H(j,:),0,'DFMethod','satterthwaite');
        assert(q==1 && isfinite(p(j)) && df(j)>0 && se(j)>0,'Invalid contrast inference.');
    end
    if byAlgorithm
        a = repelem(algs,3); c = repmat(configs(1:3),4,1);
    else
        a = repmat("Pooled",3,1); c = configs(1:3);
    end
    C = localContrastTable(a,c,d,se,df,p);
end

function C = localContrastTable(algorithm,configuration,logRatio,standardError,DF,rawP)
%LOCALCONTRASTTABLE Assemble one contrast table with ratios, reduction percentages and 95% intervals.
%   The holmP column is NaN here and is filled after the multiplicity correction.
    tcrit = tinv(0.975,DF);
    ratio = exp(logRatio);
    ratioLower = exp(logRatio-tcrit.*standardError);
    ratioUpper = exp(logRatio+tcrit.*standardError);
    reductionPercent = 100*(1-1./ratio);
    reductionLower = 100*(1-1./ratioLower);
    reductionUpper = 100*(1-1./ratioUpper);
    holmP = nan(size(rawP));
    C = table(algorithm,configuration,logRatio,standardError,DF,ratio,ratioLower,ratioUpper, ...
        reductionPercent,reductionLower,reductionUpper,rawP,holmP);
end

function C = localMissingContrasts(id,offset,n,configs)
%LOCALMISSINGCONTRASTS Placeholder pooled rows (NaN statistics) for a model that could not be fitted.
%   Keeps the model id, offset and sample size so the row can still be reported.
    x = nan(3,1);
    C = localContrastTable(repmat("Pooled",3,1),configs(1:3),x,x,x,x);
    C.Model = repmat(id,3,1); C.Offset_m = repmat(offset,3,1); C.N = repmat(n,3,1);
end

function adjusted = localHolm(p)
%LOCALHOLM Holm step-down adjusted p-values in the original order.
%   Same correction as holmAdjust.m; p-values must lie in [0, 1].
    assert(all(isfinite(p) & p>=0 & p<=1),'Invalid p-values for Holm correction.');
    [ps,idx] = sort(p(:)); n = numel(ps);
    adjusted = zeros(size(p)); adjusted(idx) = min(1,cummax((n:-1:1)'.*ps));
end

function v = localFormatP(p)
%LOCALFORMATP Format a p-value as text: 'p < 0.001' or 'p = x.xxx' with three decimals.
    if p<0.001, v = "p < 0.001"; else, v = compose('p = %.3f',p); end
end

%% Variance components and a near-boundary flag for native scalar random effects.
function [V,boundary] = localVarianceTable(m)
%LOCALVARIANCETABLE Table of random-intercept and residual variances from covarianceParameters.
%   boundary is true when a random-intercept variance is at most 1e-6 times the residual
%   variance. This is a heuristic diagnostic, not a formal singularity test.
    [Psi,s2,st] = covarianceParameters(m);
    group = strings(numel(Psi)+1,1); variance = nan(size(group));
    boundary = false;
    for j=1:numel(Psi)
        assert(isscalar(Psi{j}),'This implementation expects scalar RI covariance blocks.');
        group(j)=string(st{j}.Group(1)); variance(j)=Psi{j}(1,1);
        % Heuristic diagnostic, not a formal singularity test.
        boundary = boundary || variance(j)<=1e-6*s2;
    end
    group(end)="Residual"; variance(end)=s2;
    V = table(group,variance,'VariableNames',{'Component','Variance'});
end

%% M5: direct REML using identical fixed-design/covariance blocks per position.
function [m,C,vc,AIC,logText,boundary] = localHeteroREML(T,M0,configs,algs)
    % V_p = tau^2 * 11' + diag(sigma^2_config(i)).
    % Fit on the log scale, with 1 position variance + 4 residual variances.
    % The complete balanced design permits one small covariance block, rather
    % than building a 16640-by-16640 dense covariance matrix.
    Xall = full(designMatrix(M0,'Fixed'));
    H = localContrastDesign(Xall,T,configs,algs,false);
    [gp,~] = findgroups(T.positionID); G = max(gp);
    nb = sum(gp==1); Y = zeros(nb,G);
    % Sort each position identically by configuration, algorithm and session.
    [~,ci] = ismember(string(T.configuration),configs);
    [~,ai] = ismember(string(T.algorithm),algs);
    day = str2double(string(T.sessionID));
    for k=1:G
        idx=find(gp==k); assert(numel(idx)==nb,'M5 requires balanced position blocks.');
        [~,order]=sortrows([ci(idx),ai(idx),day(idx)]); idx=idx(order);
        if k==1
            X=Xall(idx,:); configIndex=ci(idx);
        else
            assert(isequal(X,Xall(idx,:)) && isequal(configIndex,ci(idx)), ...
                'M5 requires identical design and configuration order across positions.');
        end
        Y(:,k)=T.logError(idx);
    end
    D = cell(5,1); D{1}=ones(nb);
    for j=1:4, D{j+1}=diag(double(configIndex==j)); end
    [psi,s2] = covarianceParameters(M0);
    theta0=[psi{1}(1,1);repmat(s2,4,1)];
    assert(all(theta0>0),'M5 baseline validation requires positive M0 variances.');
    [nll0,b0,V0,W0] = localREML(log(theta0),X,Y,D);
    assert(norm(b0-fixedEffects(M0),inf)<1e-6,'M5 baseline GLS does not match M0 coefficients.');
    assert(norm(V0-M0.CoefficientCovariance,'fro')/norm(V0,'fro')<1e-5, ...
        'M5 baseline covariance does not match M0.');
    % Verify the expected-information df implementation under the simpler M0.
    D0 = {D{1},eye(nb)};
    df0 = localSatterthwaite(X,G,W0,V0,D0,H);
    for j=1:3
        [~,~,~,matlabDF] = coefTest(M0,H(j,:),0,'DFMethod','satterthwaite');
        assert(abs(df0(j)-matlabDF)<1,'M5 df implementation fails the M0 validation.');
    end
    objective=@(q)localREML(q,X,Y,D);
    opts=optimset('Display','off','MaxIter',4000,'MaxFunEvals',8000,'TolX',1e-8,'TolFun',1e-7);
    % Deterministic two starts; select the best converged result.
    q0=log(theta0);
    qStart2=q0+[0.2;-0.3;0.3;0.1;-0.1];
    [q1,f1,e1]=fminsearch(objective,q0,opts);
    [q2,f2,e2]=fminsearch(objective,qStart2,opts);
    assert(e1>0 && e2>0 && abs(f1-f2)<1e-4,'M5 optimization did not agree from both starts.');
    if f1<=f2, q=q1; else, q=q2; end
    [nll,b,V,W]=localREML(q,X,Y,D); theta=exp(q(:));
    assert(isfinite(nll) && nll<=nll0+1e-5,'M5 REML is worse than nested M0.');
    % Numerical first-order check in log-variance parameterization.
    grad=zeros(5,1); step=1e-4;
    for j=1:5
        h=zeros(5,1); h(j)=step;
        grad(j)=(objective(q+h)-objective(q-h))/(2*step);
    end
    assert(norm(grad,inf)<0.05,'M5 optimization gradient check failed.');
    df=localSatterthwaite(X,G,W,V,D,H);
    d=H*b; se=sqrt(diag(H*V*H'));
    p=2*tcdf(-abs(d./se),df);
    C=localContrastTable(repmat("Pooled",3,1),configs(1:3),d,se,df,p);
    % Both models use the same fixed design and data. Align likelihood convention
    % with MATLAB via the M0 restricted likelihood difference (constants cancel).
    % MATLAB AIC counts fixed effects and covariance parameters; M5 adds three.
    AIC=M0.ModelCriterion.AIC+2*(nll-nll0)+2*(5-2);
    group=["positionID";"Residual_"+configs];
    vc=table(group,theta,'VariableNames',{'Component','Variance'});
    boundary=theta(1)<=1e-6*mean(theta(2:end)) || min(theta(2:end))<=1e-6*max(theta(2:end));
    logText=compose('Direct REML; two exit flags %d/%d; objective gap %.3g; max gradient %.3g; M0 coefficient/covariance/df checks passed.', ...
        e1,e2,abs(f1-f2),norm(grad,inf));
    m=struct('FixedEffects',b,'CoefficientCovariance',V,'VarianceParameters',theta, ...
        'CoefficientNames',{M0.CoefficientNames},'AIC',AIC,'REMLobjective',nll, ...
        'baselineREMLobjective',nll0,'DFMethod','Expected-information Satterthwaite', ...
        'ExitFlags',[e1,e2],'Gradient',grad);
end

function [nll,b,C,W] = localREML(q,X,Y,D)
%LOCALREML Negative REML log-likelihood for log-scale variance components.
%   theta = exp(q) and V = sum_j theta_j*D{j}. nll is Inf when V or the fixed-effects
%   information is not positive definite. b are the fixed effects; C is the scaled
%   fixed-effect covariance and W = inv(V), both returned only when requested.
    theta=exp(q(:)); nll=Inf; b=[]; C=[]; W=[];
    if any(~isfinite(theta) | theta<=0), return; end
    [nb,G]=size(Y); p=size(X,2);
    V=zeros(nb);
    for j=1:numel(theta), V=V+theta(j)*D{j}; end
    [L,flag]=chol(V,'lower'); if flag~=0, return; end
    Xw=L\X; Yw=L\Y;
    A=G*(Xw'*Xw); [R,flag]=chol(A); if flag~=0, return; end
    b=R\(R'\(Xw'*sum(Yw,2)));
    E=Yw-Xw*b;
    nll=0.5*((nb*G-p)*log(2*pi)+2*G*sum(log(diag(L)))+ ...
        2*sum(log(diag(R)))+sum(E(:).^2));
    if nargout>2, C=R\(R'\eye(p)); end
    if nargout>3, W=L'\(L\eye(nb)); end
end

function df = localSatterthwaite(X,G,W,C,D,H)
    % Expected REML information: I_ij = tr(P D_i P D_j)/2.
    % Orthogonal transformation over the G equal position blocks reduces P
    % to G-1 blocks W and one block W-WX(X'WX)^(-1)X'W.
    WX=W*X;
    P0=W-G*WX*C*WX';
    m=numel(D); I=zeros(m); dC=cell(m,1);
    for i=1:m
        dC{i}=G*C*(WX'*D{i}*WX)*C;
        for j=1:i
            I(i,j)=0.5*((G-1)*trace(W*D{i}*W*D{j})+trace(P0*D{i}*P0*D{j}));
            I(j,i)=I(i,j);
        end
    end
    [~,flag]=chol(I); assert(flag==0 && rcond(I)>1e-12,'M5 variance information ill-conditioned.');
    df=nan(size(H,1),1);
    for k=1:size(H,1)
        h=H(k,:); v=h*C*h'; g=zeros(m,1);
        for i=1:m, g(i)=h*dC{i}*h'; end
        vv=g'*(I\g);
        assert(v>0 && vv>0 && isfinite(vv),'Invalid Satterthwaite variance.');
        df(k)=2*v^2/vv;
    end
end

%% LaTeX helpers reused from the supplied MAIN script.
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