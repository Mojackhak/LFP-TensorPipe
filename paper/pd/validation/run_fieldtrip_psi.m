function run_fieldtrip_psi(fieldtrip_root, waveforms, output, fieldtrip_commit)
% Estimate signed PSI from native FieldTrip spectral coefficients.

addpath(fieldtrip_root);
global ft_default;
ft_default.trackusage = false;
ft_default.showcallinfo = 'no';
ft_defaults;

inputs = load(fullfile(output, 'data', 'psi_fieldtrip_inputs.mat'));
frequencies = inputs.frequencies_hz;
bands = unique(inputs.band_index, 'stable');
settings = numel(inputs.bandwidth_products);
records = numel(inputs.record_names);
psi = nan(settings, records, 2, numel(bands), numel(inputs.centers));
options = struct('method', 'psi', 'bandwidth', 0, 'normalize', 'no', 'feedback', 'none');
fieldtrip_reduction_max_abs_difference = 0;

for record = 1:records
    source = load(fullfile(waveforms, [inputs.record_names{record} '.mat']), 'data');
    raw = source.data;
    assert(isequal(raw.label(:), {'A'; 'B'}), 'Unexpected waveform channel order.');
    for setting = 1:settings
        product = inputs.bandwidth_products(setting);
        cfg = struct('output', 'powandcsd', 'foi', frequencies, 'toi', raw.time{1}, ...
            'pad', 'maxperlen', 'polyremoval', -1, 'verbose', 'no', 'feedback', 'none', 'channelcmb', {{'A', 'B'}});
        if isnan(product)
            cfg.method = 'wavelet';
            cfg.width = inputs.cycles(setting, :);
            cfg.gwidth = 5;
        else
            cfg.method = 'mtmconvol';
            cfg.taper = 'dpss';
            cfg.dpsszeromean = 'yes';
            cfg.dpsscenter = 'earlier';
            cfg.t_ftimwin = inputs.windows_s(setting, :);
            cfg.tapsmofrq = product ./ (2 * cfg.t_ftimwin);
        end
        spectrum = ft_freqanalysis(cfg, raw);
        assert(isequal(spectrum.freq(:), frequencies(:)) && ...
            numel(spectrum.time) == numel(cfg.toi) && max(abs(spectrum.time(:) - cfg.toi(:))) < 1e-10, ...
            'Unexpected FieldTrip spectral axes.');
        assert(isequal(spectrum.label(:), {'A'; 'B'}) && isequal(spectrum.labelcmb, {'A', 'B'}), ...
            'Unexpected FieldTrip spectral channel order.');
        active = find(inputs.active_mask(setting, :));
        centers = double(inputs.centers(active));
        for band = 1:numel(bands)
            indices = inputs.band_index == bands(band);
            radius = double(inputs.averaging_radii(setting, band));
            power_a = window_mean(reshape(spectrum.powspctrm(1, indices, :), nnz(indices), []), centers, radius);
            power_b = window_mean(reshape(spectrum.powspctrm(2, indices, :), nnz(indices), []), centers, radius);
            cross = window_mean(reshape(spectrum.crsspctrm(1, indices, :), nnz(indices), []), centers, radius);
            valid = all(isfinite(cross) & isfinite(power_a) & isfinite(power_b) & power_a > 0 & power_b > 0, 1);
            if ~any(valid)
                continue;
            end
            averaged = struct('label', {raw.label}, 'freq', frequencies(indices), ...
                'time', centers(valid) / inputs.sfreq, 'dimord', 'chan_chan_freq_time');
            averaged.crsspctrm = zeros(2, 2, nnz(indices), nnz(valid));
            averaged.crsspctrm(1, 1, :, :) = power_a(:, valid);
            averaged.crsspctrm(2, 2, :, :) = power_b(:, valid);
            averaged.crsspctrm(1, 2, :, :) = cross(:, valid);
            averaged.crsspctrm(2, 1, :, :) = conj(cross(:, valid));
            result = ft_connectivityanalysis(options, averaged);
            assert(isequal(result.label(:), {'A'; 'B'}) && isequal(result.freq(:), averaged.freq(:)) && ...
                isequal(result.time(:), averaged.time(:)), 'Unexpected FieldTrip PSI axes.');
            forward = reshape(sum(result.psispctrm(1, 2, 1:end-1, :), 3), 1, []);
            backward = reshape(sum(result.psispctrm(2, 1, 1:end-1, :), 3), 1, []);
            psi(setting, record, 1, band, active(valid)) = forward;
            psi(setting, record, 2, band, active(valid)) = backward;
            if record <= 2
                coherency = cross(:, valid) ./ sqrt(power_a(:, valid) .* power_b(:, valid));
                direct = sum(imag(conj(coherency(1:end-1, :)) .* coherency(2:end, :)), 1);
                error = max(abs([forward - direct, backward + direct]));
                assert(error <= 1e-12, 'FieldTrip PSI reduction disagrees with the signed adjacent products.');
                fieldtrip_reduction_max_abs_difference = max(fieldtrip_reduction_max_abs_difference, error);
            end
        end
    end
    if mod(record, 5) == 0 || record == records
        fprintf('FieldTrip PSI %d/%d waveforms.\n', record, records);
    end
end
matlab_release = version('-release');
save(fullfile(output, 'data', 'psi_fieldtrip.mat'), 'psi', 'fieldtrip_commit', 'matlab_release', ...
    'fieldtrip_reduction_max_abs_difference', '-v7');
end

function values = window_mean(spectra, centers, radius)
missing = ~isfinite(spectra);
spectra(missing) = 0;
prefix = [zeros(size(spectra, 1), 1), cumsum(spectra, 2)];
missing_prefix = [zeros(size(spectra, 1), 1), cumsum(missing, 2)];
first = centers - radius + 1;
last = centers + radius + 2;
values = (prefix(:, last) - prefix(:, first)) / (2 * radius + 1);
values(missing_prefix(:, last) ~= missing_prefix(:, first)) = nan;
end
