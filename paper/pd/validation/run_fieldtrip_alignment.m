function run_fieldtrip_alignment(fieldtrip_root, input_path, output_path)
% Extract the Table S8 and S9 fixed windows from full tensor-clock signals.

addpath(fieldtrip_root);
global ft_default
ft_default.trackusage = false;
ft_defaults;
assert(strcmp(which('ft_redefinetrial'), fullfile(fieldtrip_root, 'ft_redefinetrial.m')));

inputs = load(input_path);
names = fieldnames(inputs);
results = struct();
for k = 1:numel(names)
    name = names{k};
    window = inputs.(name);
    samples = reshape(window.signal, 1, []);
    data = struct();
    data.label = {'Synthetic'};
    data.fsample = window.rate;
    data.trial = {samples};
    data.time = {(0:numel(samples)-1) / window.rate};
    data.sampleinfo = [1 numel(samples)];

    % Convert [start, stop) to one-based inclusive bounds. Keep the offset signed.
    cfg = struct();
    cfg.trl = [window.start + 1, window.stop, window.start - window.event];
    segmented = ft_redefinetrial(cfg, data);
    results.([name '_trial']) = segmented.trial{1};
    results.([name '_time']) = segmented.time{1};
    results.([name '_sampleinfo']) = segmented.sampleinfo;
end
save(output_path, '-struct', 'results', '-v7');
end
