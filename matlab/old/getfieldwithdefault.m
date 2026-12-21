function val = getfieldwithdefault(s, name, defaultVal)
%GETFIELDWITHDEFAULT Read a nonempty structure field or return a default.
%
%   val = getfieldwithdefault(s, name, defaultVal)
%
%   Returns s.(name) when the field exists and is nonempty. Otherwise returns
%   defaultVal. This helper is shared by the GPR and NN option normalizers.
%
%   Author: Fernando J. Aranda
%   Universidad de Extremadura
%   Grupo de Investigación en Sistemas Sensoriales (GISS)
%   Last check: 22\06\2026

    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end
