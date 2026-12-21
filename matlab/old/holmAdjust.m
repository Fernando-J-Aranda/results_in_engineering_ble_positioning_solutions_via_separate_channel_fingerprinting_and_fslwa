function pAdjusted = holmAdjust(p)

    p = p(:);
    m = numel(p);

    [pSorted, order] = sort(p);

    adjustedSorted = (m:-1:1)' .* pSorted;
    adjustedSorted = cummax(adjustedSorted);
    adjustedSorted = min(adjustedSorted, 1);

    pAdjusted = nan(m,1);
    pAdjusted(order) = adjustedSorted;
end

%[appendix]{"version":"1.0"}
%---
