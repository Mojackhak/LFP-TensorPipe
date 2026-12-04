function run_fieldtrip_raw_power(fieldtrip_root, input_path, output_path)
% Compute the Raw Power FieldTrip surfaces on the matched Python inputs.

addpath(fieldtrip_root);
global ft_default
ft_default.trackusage = false;
ft_defaults;

inputs = load(input_path);
frequencies = inputs.frequencies;
fs = inputs.records.fsample;
rows = 1:inputs.seed_count;
white_rows = (inputs.seed_count + 1):numel(inputs.records.label);
seed_psd = cell(1, numel(inputs.bandwidth_products));
scales = nan(numel(seed_psd), numel(frequencies));
white_ratios = scales;

for index = 1:numel(inputs.bandwidth_products)
    product = inputs.bandwidth_products(index);
    cfg = [];
    cfg.output = 'pow';
    cfg.foi = frequencies;
    cfg.toi = inputs.plot_times{index};
    cfg.pad = 'maxperlen';
    cfg.polyremoval = -1;
    cfg.feedback = 'no';
    cfg.verbose = 'no';
    if isnan(product)
        cfg.method = 'wavelet';
        cfg.width = inputs.cycles(index, :);
        cfg.gwidth = 5;
    else
        cfg.method = 'mtmconvol';
        cfg.taper = 'dpss';
        cfg.dpsszeromean = 'yes';
        cfg.dpsscenter = 'earlier';
        cfg.t_ftimwin = inputs.windows(index, :);
        cfg.tapsmofrq = product ./ (2 * cfg.t_ftimwin);
    end

    estimate = ft_freqanalysis(cfg, inputs.records);
    check_grid(estimate, cfg.foi, cfg.toi);

    cfg.toi = inputs.probe_times;
    probe = ft_freqanalysis(cfg, inputs.impulse);
    check_grid(probe, cfg.foi, cfg.toi);
    kernel_energy = reshape(sum(probe.powspctrm, 3), [], 1);
    scale = (2 / fs) ./ kernel_energy;

    seed_power = estimate.powspctrm(rows, :, :);
    seed_psd{index} = seed_power .* reshape(scale, 1, [], 1);
    scales(index, :) = scale.';
    white_power = reshape(mean(estimate.powspctrm(white_rows, :, :), [1 3]), [], 1);
    white_ratios(index, :) = (white_power .* scale / (2 / fs)).';
    fprintf('FieldTrip %s, condition %d\n', cfg.method, index);
end

fieldtrip_version = ft_version;
matlab_release = version('-release');
save(output_path, 'seed_psd', 'scales', 'white_ratios', 'fieldtrip_version', 'matlab_release');
end


function check_grid(estimate, frequencies, times)
assert(isequal(estimate.freq(:), frequencies(:)), 'Unexpected FieldTrip frequency grid.');
assert(numel(estimate.time) == numel(times) && ...
    max(abs(estimate.time(:) - times(:))) < 1e-10, 'Unexpected FieldTrip time grid.');
end
