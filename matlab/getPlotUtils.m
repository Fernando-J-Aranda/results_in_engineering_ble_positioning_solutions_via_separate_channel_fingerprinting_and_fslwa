function plotUtils = getPlotUtils()
% GETPLOTUTILS Provides structure to standardize plots.
%
%   pltUtils = getPlotUtils() Create a a MATLAB structure with some
%   definitions to standardize plots.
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
plotUtils.labelSize  = 28+3;
plotUtils.titleSize  = 38+3;
plotUtils.ticsSize   = 18+3;
plotUtils.legendSize = 28+3;

plotUtils.textSize       = 35+3;
plotUtils.textTitleSize  = 40+3;
plotUtils.textSizeLabels = 30+3;
plotUtils.legendTextSize  = 30+3;

plotUtils.bigFigure.labelSize  = 35;
plotUtils.bigFigure.titleSize  = 43;
plotUtils.bigFigure.ticsSize   = 30;
plotUtils.bigFigure.legendSize = 35;


% IEEE
% Final figure size close to IEEE one-column width
plotUtils.figWidth  = 9.0;   % cm
plotUtils.figHeight = 6.5;   % cm

% Font sizes for final printed figure
plotUtils.tickSize   = 10;
plotUtils.labelSize  = 12;
plotUtils.legendSize = 9;

% Plot style
plotUtils.markerSize = 6;
plotUtils.lineWidth  = 1.4;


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
