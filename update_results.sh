 #!/bin/bash

src = 'C:\Users\34664\Main\Projects\2026_Results_in_Engineering_Colab_UPTC\results';
dst = 'C:\Users\34664\Main\Projects\2026_Results_in_Engineering_Colab_UPTC\latex\FIGURES';

if ~exist(dst, 'dir'), mkdir(dst); end

files = dir(fullfile(src, '*.pdf'));
for i = 1:numel(files)
    movefile(fullfile(src, files(i).name), dst);
    fprintf('Movido: %s\n', files(i).name);
end

dstTex = 'C:\Users\34664\Main\Projects\2026_Results_in_Engineering_Colab_UPTC\latex\TABLES';

if ~exist(dstTex, 'dir'), mkdir(dstTex); end

files = dir(fullfile(src, '*.tex'));
for i = 1:numel(files)
    movefile(fullfile(src, files(i).name), dstTex);
    fprintf('Movido: %s\n', files(i).name);
end