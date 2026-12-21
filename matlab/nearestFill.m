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
