function exportStyledFigure(fig, baseFile)
%EXPORTSTYLEDFIGURE Save a figure as vector PDF and as .fig, then close it.
%
%   exportStyledFigure(fig, baseFile) writes baseFile.pdf and baseFile.fig (baseFile: no extension).

    baseFile = char(baseFile);
    print(fig,[baseFile '.pdf'],'-dpdf','-painters');
    savefig(fig,[baseFile '.fig']);
    close(fig);
end
