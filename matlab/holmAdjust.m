function pAdjusted = holmAdjust(p)
%HOLMADJUST Holm step-down adjusted p-values, returned in the original order.
%   Not called by the current scripts; the same correction is in localHolm and
%   localHolmAdjustedP.

    p = p(:);
    m = numel(p);

    [pSorted, order] = sort(p);

    adjustedSorted = (m:-1:1)' .* pSorted;
    adjustedSorted = cummax(adjustedSorted);
    adjustedSorted = min(adjustedSorted, 1);

    pAdjusted = nan(m,1);
    pAdjusted(order) = adjustedSorted;
end
