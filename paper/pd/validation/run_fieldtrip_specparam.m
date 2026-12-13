function run_fieldtrip_specparam(fieldtrip_root, work, workers, aperiodic)
% Fit the unsmoothed SpecParam baseline spectra using FieldTrip's MATLAB FOOOF.
if nargin < 4
    aperiodic = false;
end
addpath(fieldtrip_root);
global ft_default
ft_default.trackusage = false;
ft_defaults;
addpath(fullfile(fieldtrip_root, 'specest'));
assert(exist('fmincon', 'file') == 2, 'The FieldTrip SpecParam benchmark requires constrained MATLAB FOOOF.');

if workers > 1
    cluster = parcluster('Processes');
    cluster.JobStorageLocation = fullfile(work, 'matlab_jobs');
    if ~isfolder(cluster.JobStorageLocation)
        mkdir(cluster.JobStorageLocation);
    end
    parpool(cluster, workers);
end

paths = dir(fullfile(work, 'fieldtrip_fit_input_*.mat'));
keys = {'fixed_0', 'knee_0'};
for condition = 1:numel(paths)
    inputs = load(fullfile(work, sprintf('fieldtrip_fit_input_%d.mat', condition)), ...
        'frequencies', 'times_s', 'qc_threshold', 'peak_width_limits', ...
        'max_n_peaks', 'min_peak_height', 'peak_threshold', keys{:});
    frequencies = inputs.frequencies;
    times_s = inputs.times_s;
    score_bins = frequencies >= 2 & frequencies <= 95;
    qc_threshold = inputs.qc_threshold;
    for index = 1:numel(keys)
        key = keys{index};
        options = struct('freq_range', [1 100], ...
            'peak_width_limits', inputs.peak_width_limits, 'max_peaks', inputs.max_n_peaks, ...
            'min_peak_height', inputs.min_peak_height, 'peak_threshold', inputs.peak_threshold, ...
            'aperiodic_mode', extractBefore(key, '_'), 'power_line', 'inf', 'peak_type', 'gaussian');
        psd = inputs.(key);
        jobs = cell(size(psd, 1), 1);
        parameter_jobs = cell(size(jobs));
        fprintf('FieldTrip FOOOF start, condition %d, %s\n', condition, key);
        parfor (seed = 1:numel(jobs), workers * (workers > 1))
            [jobs{seed}, parameter_jobs{seed}] = fit_seed(squeeze(psd(seed, :, :)), ...
                frequencies, score_bins, options, qc_threshold, aperiodic);
            fprintf('FieldTrip FOOOF %s, condition %d, seed %d\n', key, condition, seed);
        end
        fitted_parameters = cat(1, parameter_jobs{:});
        n_parameters = size(fitted_parameters, 2) - 2;
        parameters = fitted_parameters(:, 1:n_parameters, :);
        r_squared = reshape(fitted_parameters(:, end - 1, :), size(psd, 1), size(psd, 3));
        qc_pass = reshape(fitted_parameters(:, end, :), size(psd, 1), size(psd, 3)) == 1;
        if aperiodic
            path = fullfile(work, sprintf('aperiodic_fieldtrip_%d_%s.mat', condition, key));
            save(path, 'parameters', 'r_squared', 'qc_pass', 'times_s', '-v6');
        else
            periodic_db = cat(1, jobs{:});
            path = fullfile(work, sprintf('fieldtrip_%d_%s.mat', condition, key));
            save(path, 'periodic_db', 'parameters', 'r_squared', 'qc_pass', 'times_s', '-v6');
        end
    end
end
end


function [fitted, fitted_parameters] = fit_seed(psd, frequencies, score_bins, options, qc_threshold, aperiodic)
valid = all(isfinite(psd) & psd > 0, 1);
n_parameters = 2 + strcmp(options.aperiodic_mode, 'knee');
fitted_parameters = nan(1, n_parameters + 2, size(psd, 2));
if aperiodic
    fitted = fitted_parameters;
else
    fitted = nan(1, nnz(score_bins), size(psd, 2));
end
if ~any(valid)
    return;
end

% A batch of time columns is represented as virtual channels in one static fit.
spectra = permute(psd(:, valid), [3, 2, 1]);
ft_progress('init', 'none');
[fit_frequencies, fits] = ft_specest_fitparametric(spectra, frequencies, options, 'fooof');
ft_progress('close');
assert(isequal(fit_frequencies(:), frequencies(:)), 'Unexpected FieldTrip fit frequency grid.');
periodic = reshape([fits.peak_fit], numel(frequencies), []);
parameters = reshape([fits.aperiodic_params], [], nnz(valid));
quality = [fits.r_squared];
fit_valid = isfinite(quality) & quality >= qc_threshold & ...
    all(isfinite(parameters), 1) & all(isfinite(periodic) & periodic > 0, 1);
positions = find(valid);
log_ap = log10(reshape([fits.ap_fit], numel(frequencies), []));
if strcmp(options.aperiodic_mode, 'fixed')
    % Brainstorm exports the magnitude of parameter 2 even in fixed mode.
    parameters(2, :) = parameters(2, :) .* sign(log_ap(1, :) - log_ap(end, :));
    reconstructed = parameters(1, :) - log10(frequencies(:)) .* parameters(2, :);
else
    reconstructed = parameters(1, :) - log10(parameters(2, :) + frequencies(:).^parameters(3, :));
end
error = abs(reconstructed(:, fit_valid) - log_ap(:, fit_valid));
assert(all(error < 1e-9, 'all'), 'Aperiodic parameters do not reconstruct FieldTrip ap_fit.');
fitted_parameters(1, :, positions) = reshape([parameters; quality; double(fit_valid)], ...
    1, n_parameters + 2, nnz(valid));
if aperiodic
    fitted = fitted_parameters;
else
    fitted(1, :, positions(fit_valid)) = reshape(10 * log10(periodic(score_bins, fit_valid)), ...
        1, nnz(score_bins), nnz(fit_valid));
end
end
