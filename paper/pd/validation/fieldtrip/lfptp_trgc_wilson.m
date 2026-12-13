function [transfer, noise, model_csd] = lfptp_trgc_wilson(spectrum, frequencies, pair_count, iterations)
% Run the FieldTrip bivariate solver with one independent pair per window.
pairs = reshape(1:2 * pair_count, 2, pair_count)';
[transfer, noise, model_csd] = sfactorization_wilson2x2( ...
    spectrum, frequencies, iterations, 1e-9, pairs, 'none', 'chol', true, false);
end
