function run_fieldtrip_coherence(fieldtrip_root, run_dir, fieldtrip_commit, undirected_inputs, brainstorm)
% Estimate C1 Coherence from native FieldTrip spectral matrices.
% run_dir is the Coherence metric directory containing data and figures.

addpath(fieldtrip_root);
global ft_default
ft_default.trackusage = false;
ft_default.showcallinfo = 'no';
ft_defaults;
if nargin == 5
    run_brainstorm_phase(run_dir, load(undirected_inputs), fieldtrip_commit, brainstorm);
    return;
end
if nargin == 4
    run_undirected(run_dir, load(undirected_inputs), fieldtrip_commit);
    return;
end

inputs = load(fullfile(run_dir, 'data', 'coherence_fieldtrip_inputs.mat'));
frequencies = inputs.frequencies_hz;
sfreq = inputs.sfreq;
all_centers = double(inputs.centers);
averaging_radii = double(inputs.averaging_radii);
support_radii = double(inputs.support_radii);
settings = numel(inputs.bandwidth_products);
records = numel(inputs.record_names);
coherence = nan(settings, records, numel(frequencies), numel(all_centers));
batch_size = 24;
kernel_reference = abs(probe_coherency(inputs, batch_size));

config_coh = struct('method', 'coh', 'complex', 'abs', 'feedback', 'none');
for record = 1:records
    input_path = fullfile(run_dir, 'data', 'waveforms', [inputs.record_names{record} '.mat']);
    source = load(input_path, 'data');
    raw = source.data;
    for setting = 1:settings
        active = logical(inputs.active_mask(setting, :));
        centers = all_centers(active);
        averaged = struct('label', {raw.label}, 'freq', frequencies, ...
            'time', centers / sfreq, 'dimord', 'chan_chan_freq_time');
        averaged.crsspctrm = nan(2, 2, numel(frequencies), numel(centers));
        for first = 1:batch_size:numel(frequencies)
            indices = first:min(first + batch_size - 1, numel(frequencies));
            config = spectral_config(inputs, setting, indices, raw.time{1}, 'powandcsd');
            config.channelcmb = {'A', 'B'};
            spectra = ft_freqanalysis(config, raw);
            check_grid(spectra, config);
            assert(isequal(spectra.labelcmb, {'A', 'B'}), 'Unexpected FieldTrip pair order.');
            for index = 1:numel(indices)
                frequency = indices(index);
                radius = averaging_radii(setting, frequency);
                support = support_radii(setting, frequency);
                valid = (centers - support >= 0) & ...
                    (centers + support < numel(raw.time{1}));
                power_a = reshape(spectra.powspctrm(1, index, :), 1, []);
                power_b = reshape(spectra.powspctrm(2, index, :), 1, []);
                cross = reshape(spectra.crsspctrm(1, index, :), 1, []);
                averaged.crsspctrm(1, 1, frequency, valid) = ...
                    window_mean(power_a, centers(valid), radius);
                averaged.crsspctrm(2, 2, frequency, valid) = ...
                    window_mean(power_b, centers(valid), radius);
                average_cross = window_mean(cross, centers(valid), radius);
                averaged.crsspctrm(1, 2, frequency, valid) = average_cross;
                averaged.crsspctrm(2, 1, frequency, valid) = conj(average_cross);
            end
        end
        estimate = ft_connectivityanalysis(config_coh, averaged);
        assert(isequal(estimate.freq(:), frequencies(:)) && ...
            isequal(estimate.time(:), averaged.time(:)), 'Unexpected Coherence output grid.');
        coherence(setting, record, :, active) = estimate.cohspctrm(1, 2, :, :);
    end
    fprintf('FieldTrip %d/%d records.\n', record, records);
end
fieldtrip_version = ft_version;
matlab_release = version('-release');
save(fullfile(run_dir, 'data', 'coherence_fieldtrip.mat'), ...
    'coherence', 'kernel_reference', 'fieldtrip_version', 'fieldtrip_commit', 'matlab_release', '-v7');
end


function kernel_reference = probe_coherency(inputs, batch_size)
frequencies = inputs.frequencies_hz;
sfreq = inputs.sfreq;
support_radii = double(inputs.support_radii);
settings = numel(inputs.bandwidth_products);
kernel_reference = nan(settings, 2, numel(frequencies));

% Keep the complete response of every wavelet or taper inside the probe.
probe_samples = round(ceil(2 * max(support_radii(:)) / sfreq + 2) * sfreq);
probe = struct('label', {{'Impulse'}}, 'fsample', sfreq);
probe.time = {(0:probe_samples-1) / sfreq};
probe.trial = {zeros(1, probe_samples)};
probe.trial{1}(floor(probe_samples / 2) + 1) = 1;
for setting = 1:settings
    for first = 1:batch_size:numel(frequencies)
        indices = first:min(first + batch_size - 1, numel(frequencies));
        config = spectral_config(inputs, setting, indices, probe.time{1}, 'fourier');
        impulse = ft_freqanalysis(config, probe);
        check_grid(impulse, config);
        coefficients = reshape(impulse.fourierspctrm, [], numel(indices), probe_samples);
        coefficients(~isfinite(coefficients)) = 0;
        response = sum(abs(fft(coefficients, numel(inputs.reference_psd), 3)).^2, 1);
        response = reshape(response, numel(indices), []);
        reference = (inputs.reference_csd * response.') ./ ...
            (inputs.reference_psd * response.');
        kernel_reference(setting, :, indices) = reshape(reference, 1, 2, []);
    end
end
fprintf('FieldTrip kernel references completed for %d settings.\n', settings);

end


function run_undirected(run_dir, inputs, fieldtrip_commit)
% Reuse the native FieldTrip spectra for each pair and setting.
metrics = {'imcoh_abs', 'plv', 'wpli'};
for metric = metrics
    folder = fullfile(inputs.output, metric{1}, 'data');
    if ~isfolder(folder)
        mkdir(folder);
    end
end
frequencies = inputs.frequencies_hz;
settings = numel(inputs.setting_ids);
records = numel(inputs.record_names);
batch_size = 24;
kernel_reference = abs(imag(probe_coherency(inputs, batch_size)));
save(fullfile(inputs.output, 'imcoh_abs', 'data', 'fieldtrip_kernel_reference.mat'), ...
    'kernel_reference', '-v7');
checks = zeros(settings, numel(metrics));

for setting = 1:settings
    centers = double(inputs.native_centers{setting});
    shape = [records, numel(frequencies), numel(centers)];
    result = cell(1, numel(metrics));
    for index = 1:numel(metrics)
        result{index} = nan(shape);
    end
    for record = 1:records
        input_path = fullfile(run_dir, 'data', 'waveforms', [inputs.record_names{record} '.mat']);
        source = load(input_path, 'data');
        raw = source.data;
        for first = 1:batch_size:numel(frequencies)
            indices = first:min(first + batch_size - 1, numel(frequencies));
            config = spectral_config(inputs, setting, indices, raw.time{1}, 'powandcsd');
            config.channelcmb = {'A', 'B'};
            spectra = ft_freqanalysis(config, raw);
            check_grid(spectra, config);
            assert(isequal(spectra.labelcmb, {'A', 'B'}), 'Unexpected FieldTrip pair order.');
            for index = 1:numel(indices)
                frequency = indices(index);
                radius = double(inputs.averaging_radii(setting, frequency));
                support = double(inputs.support_radii(setting, frequency));
                valid = centers - support >= 0 & centers + support < numel(raw.time{1});
                time = centers(valid);
                a = reshape(spectra.powspctrm(1, index, :), 1, []);
                b = reshape(spectra.powspctrm(2, index, :), 1, []);
                cross = reshape(spectra.crsspctrm(1, index, :), 1, []);
                cross_mean = window_mean(cross, time, radius);
                normalizer = sqrt(window_mean(a, time, radius) .* window_mean(b, time, radius));
                observed = {
                    abs(imag(cross_mean)) ./ normalizer;
                    abs(window_mean(cross ./ abs(cross), time, radius));
                    abs(imag(cross_mean)) ./ window_mean(abs(imag(cross)), time, radius)
                };
                roundoff = observed{3} > 1 & observed{3} <= 1 + 1e-10;
                observed{3}(roundoff) = 1;
                for m = 1:numel(metrics)
                    result{m}(record, frequency, valid) = observed{m};
                end
                if record <= 2 && frequencies(frequency) == 16
                    target = round(30 * inputs.sfreq);
                    position = find(time == target, 1);
                    inner = (target - radius : target + radius) + 1;
                    difference = verify_metrics(raw.label, frequencies(frequency), ...
                        a(inner), b(inner), cross(inner), cellfun(@(row) row(position), observed));
                    checks(setting, :) = max(checks(setting, :), difference);
                end
            end
        end
        if mod(record, 10) == 0
            fprintf('FieldTrip %s %d/%d records.\n', inputs.setting_ids{setting}, record, records);
        end
    end
    for m = 1:numel(metrics)
        values = result{m};
        save(fullfile(inputs.output, metrics{m}, 'data', ...
            ['fieldtrip_' inputs.setting_ids{setting} '.mat']), 'values', '-v7');
    end
    fprintf('FieldTrip %s production maximum difference %.3g.\n', ...
        inputs.setting_ids{setting}, max(checks(setting, :)));
end

details = struct('fieldtrip_commit', fieldtrip_commit, ...
    'matlab_release', version('-release'), 'metrics', {metrics}, ...
    'production_max_abs_difference', checks);
file = fopen(fullfile(inputs.output, 'coherence', 'data', 'undirected_fieldtrip_checks.json'), 'w');
fprintf(file, '%s\n', jsonencode(details));
fclose(file);
end


function run_brainstorm_phase(run_dir, inputs, fieldtrip_commit, options)
% Pair native Brainstorm Morlet and the existing DPSS path with Brainstorm metrics.
addpath(fullfile(options.root, 'toolbox', 'connectivity'));
addpath(fullfile(options.root, 'toolbox', 'timefreq'));
check_dir = fullfile(options.output, 'coherence', 'data');
if ~isfolder(check_dir)
    mkdir(check_dir);
end
metrics = {'ciplv', 'pli'};
frequencies = inputs.frequencies_hz;
batch_size = 24;
record_count = options.record_count;
assert(record_count >= 2 && record_count <= numel(inputs.record_names), 'Invalid record count.');
for setting = options.settings
    name = inputs.setting_ids{setting};
    centers = double(inputs.native_centers{setting});
    shape = [record_count, numel(frequencies), numel(centers)];
    values = {nan(shape), nan(shape)};
    use_morlet = isnan(inputs.bandwidth_products(setting));
    fwhm = inputs.cycles(setting, :) .* sqrt(2 * log(2)) ./ (pi * frequencies);
    kernel_checks = [];
    if use_morlet
        kernel_checks = check_brainstorm_kernel(frequencies, fwhm, inputs.sfreq);
    end
    max_difference = zeros(1, numel(metrics));
    probe_count = 0;
    for record = 1:record_count
        input_path = fullfile(run_dir, 'data', 'waveforms', [inputs.record_names{record} '.mat']);
        source = load(input_path, 'data');
        raw = source.data;
        assert(isequal(raw.label(:), {'A'; 'B'}), 'Unexpected input channel order.');
        times = raw.time{1};
        signals = raw.trial{1};
        if use_morlet
            signals = signals - mean(signals, 2);
        end
        for first = 1:batch_size:numel(frequencies)
            indices = first:min(first + batch_size - 1, numel(frequencies));
            if ~use_morlet
                config = spectral_config(inputs, setting, indices, times, 'powandcsd');
                config.channelcmb = {'A', 'B'};
                spectra = ft_freqanalysis(config, raw);
                check_grid(spectra, config);
                assert(isequal(spectra.labelcmb, {'A', 'B'}), 'Unexpected spectral pair order.');
            end
            for index = 1:numel(indices)
                f_idx = indices(index);
                radius = double(inputs.averaging_radii(setting, f_idx));
                support = double(inputs.support_radii(setting, f_idx));
                if use_morlet
                    f = frequencies(f_idx);
                    tf = morlet_transform(signals, times, f, f, fwhm(f_idx), 'n');
                    cross = tf(1, :) .* conj(tf(2, :));
                    kernel_radius = ceil(3 * fwhm(f_idx) * inputs.sfreq / sqrt(8 * log(2)));
                    support = max(support, radius + kernel_radius);
                else
                    cross = reshape(spectra.crsspctrm(1, index, :), 1, []);
                end
                valid = centers - support >= 0 & centers + support < numel(times);
                time = centers(valid);
                phase_mean = window_mean(bst_phase_sync('unitphase', cross), time, radius);
                sign_mean = window_mean(bst_phase_sync('lagsign', cross), time, radius);
                estimates = {abs(bst_phase_sync('ciplv', phase_mean, 1)), ...
                             abs(bst_phase_sync('pli', sign_mean, 1))};
                for metric = 1:numel(metrics)
                    values{metric}(record, f_idx, valid) = estimates{metric};
                end
                if record <= 2 && ismember(frequencies(f_idx), [16, 25])
                    for probe = round([30, 60, 90] * inputs.sfreq)
                        position = find(time == probe, 1);
                        assert(~isempty(position), 'Expected a native validation center.');
                        window = cross((probe - radius : probe + radius) + 1);
                        phase = mean(window ./ abs(window));
                        direct = [abs(imag(phase)) / sqrt(1 - real(phase)^2), ...
                                  abs(mean(sign(imag(window))))];
                        observed = cellfun(@(data) data(position), estimates);
                        difference = abs(observed - direct);
                        assert(all(isfinite(difference) & difference <= 1e-10), ...
                            'Brainstorm phase reduction disagrees with the direct calculation.');
                        max_difference = max(max_difference, difference);
                        probe_count = probe_count + 1;
                    end
                end
            end
        end
        if record == record_count || mod(record, 5) == 0
            fprintf('Brainstorm %s %d/%d records.\n', name, record, record_count);
        end
    end
    for metric = 1:numel(metrics)
        folder = fullfile(options.output, metrics{metric}, 'data');
        if ~isfolder(folder)
            mkdir(folder);
        end
        product = struct('values', values{metric}, 'centers', centers, ...
                         'frequencies', frequencies, 'record_names', {inputs.record_names(1:record_count)});
        save(fullfile(folder, ['brainstorm_' name '.mat']), '-struct', 'product', '-v7');
    end
    checks = struct('setting', name, 'records', record_count, 'fieldtrip_commit', fieldtrip_commit, ...
        'brainstorm_commit', options.commit, 'runtime', options.runtime, 'runtime_version', version, ...
        'metrics', {metrics}, 'max_same_input_difference', max_difference, ...
        'probe_count', probe_count, 'morlet_kernel_checks', kernel_checks);
    file = fopen(fullfile(check_dir, ['brainstorm_checks_' name '.json']), 'w');
    fprintf(file, '%s\n', jsonencode(checks));
    fclose(file);
end
end


function checks = check_brainstorm_kernel(frequencies, fwhm, sfreq)
% Check the discrete impulse center and half-maximum width at both beta peaks.
for i = 1:2
    peaks = [16, 25];
    frequency = peaks(i);
    width = fwhm(frequencies == frequency);
    middle = ceil(3 * width * sfreq / sqrt(8 * log(2))) + 4;
    impulse = zeros(1, 2 * middle - 1);
    impulse(middle) = 1;
    times = (0:numel(impulse) - 1) / sfreq;
    envelope = abs(morlet_transform(impulse, times, frequency, frequency, width, 'n'));
    [height, center] = max(envelope);
    width_s = sum(envelope >= height / 2) / sfreq;
    assert(abs(center - middle) <= 1 && abs(width_s - width) <= 2 / sfreq, ...
        'Unexpected Brainstorm wavelet alignment.');
    checks(i) = struct('frequency_hz', frequency, 'target_fwhm_s', width, ...
        'measured_fwhm_s', width_s, 'center_error_samples', center - middle);
end
end


function differences = verify_metrics(labels, frequency, a, b, cross, observed)
% One inner time center is one observation in FieldTrip's connectivity routines.
repeat = struct('label', {labels}, 'freq', frequency, 'dimord', 'rpt_chan_chan_freq');
repeat.crsspctrm = zeros(numel(cross), 2, 2);
repeat.crsspctrm(:, 1, 1) = a(:);
repeat.crsspctrm(:, 2, 2) = b(:);
repeat.crsspctrm(:, 1, 2) = cross(:);
repeat.crsspctrm(:, 2, 1) = conj(cross(:));
options = {
    struct('method', 'coh', 'complex', 'absimag', 'feedback', 'none');
    struct('method', 'plv', 'complex', 'abs', 'feedback', 'none');
    struct('method', 'wpli', 'feedback', 'none')
};
fields = {'cohspctrm', 'plvspctrm', 'wplispctrm'};
differences = zeros(1, numel(options));
for index = 1:numel(options)
    checked = ft_connectivityanalysis(options{index}, repeat);
    values = checked.(fields{index});
    differences(index) = abs(abs(values(1, 2)) - observed(index));
end
assert(all(differences <= 1e-10), 'FieldTrip reduction check failed: %s.', mat2str(differences));
end


function config = spectral_config(inputs, setting, indices, times, output)
config = struct('output', output, 'foi', inputs.frequencies_hz(indices), ...
    'toi', times, 'pad', 'maxperlen', 'polyremoval', -1, ...
    'verbose', 'no', 'feedback', 'none');
product = inputs.bandwidth_products(setting);
if isnan(product)
    config.method = 'wavelet';
    config.width = inputs.cycles(setting, indices);
    config.gwidth = 5;
else
    config.method = 'mtmconvol';
    config.taper = 'dpss';
    config.dpsszeromean = 'yes';
    config.dpsscenter = 'earlier';
    config.t_ftimwin = inputs.windows_s(setting, indices);
    config.tapsmofrq = product ./ (2 * config.t_ftimwin);
end
end


function values = window_mean(spectrum, centers, radius)
missing = ~isfinite(spectrum);
spectrum(missing) = 0;
prefix = [0, cumsum(spectrum)];
missing_prefix = [0, cumsum(missing)];
first = centers - radius + 1;
last = centers + radius + 2;
values = (prefix(last) - prefix(first)) / (2 * radius + 1);
values(missing_prefix(last) ~= missing_prefix(first)) = nan;
end


function check_grid(result, config)
assert(isequal(result.freq(:), config.foi(:)), 'Unexpected FieldTrip frequency grid.');
assert(numel(result.time) == numel(config.toi) && ...
    max(abs(result.time(:) - config.toi(:))) < 1e-10, 'Unexpected FieldTrip time grid.');
end
