function fig = createStyledFigure(style)
%CREATESTYLEDFIGURE Create a figure with the common size and paper settings.
%
%   fig = createStyledFigure(style) creates a figure of style.widthCm by style.heightCm (style from
%   getFigureStyle). The paper size is the same, so the exported PDF has exactly the figure size.

    fig = figure('Units','centimeters','Position',[2 2 style.widthCm style.heightCm], ...
        'PaperUnits','centimeters','PaperSize',[style.widthCm style.heightCm], ...
        'PaperPosition',[0 0 style.widthCm style.heightCm], ...
        'Color','w','Visible',style.visibility);
end
