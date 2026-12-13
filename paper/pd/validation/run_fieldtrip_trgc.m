function run_fieldtrip_trgc(fieldtrip_root, output, commit, selected_setting)
% Run FieldTrip Wilson and Granger on the paired, sample-aligned CSDs.

if nargin < 4
    selected_setting = '';
end
addpath(fieldtrip_root);
global ft_default;
ft_default.trackusage = 'no';
ft_defaults;
ft_hastoolbox('connectivity', 1);
source = fullfile(fieldtrip_root, 'connectivity');
solver = tempname;
mkdir(fullfile(solver, 'private'));
bridge = fullfile(fileparts(mfilename('fullpath')), 'fieldtrip', 'lfptp_trgc_wilson.m');
copyfile(bridge, solver);
copyfile(fullfile(source, 'private', '*.m'), fullfile(solver, 'private'));
mex_directory = getenv('LFPTP_TRGC_MEX_DIR');
if ~isempty(mex_directory)
    for helper = ["det2x2", "inv2x2", "mtimes2x2"]
        copyfile(fullfile(mex_directory, helper + "." + mexext), fullfile(solver, 'private'));
    end
end
addpath(solver, '-begin');
cleanup = onCleanup(@() remove_solver(solver)); %#ok<NASGU>

run = jsondecode(fileread(fullfile(output, 'data', 'trgc_run.json')));
work = fullfile(output, 'work');
residual_limit = 1e-3;
subdivisions = 4;
iterations = 20;
for s = 1:numel(run.settings)
    setting = run.settings(s).name;
    if ~isempty(selected_setting) && ~strcmp(setting, selected_setting)
        continue;
    end
    tic;
    valid = 0;
    total = 0;
    for r = 1:numel(run.record_names)
        stem = fullfile(work, [setting '_' run.record_names{r}]);
        data = load([stem '.mat']);
        nt = numel(run.settings(s).centers);
        gc = nan(2, 2, data.nfreq, nt);
        residual = nan(data.nfreq, nt, 2);
        for j = 1:numel(data.groups)
            group = data.groups{j};
            [fit_gc, fit_residual] = group_gc(group, residual_limit, subdivisions, iterations);
            gc(:, :, group.output_index, :) = fit_gc(:, :, group.keep_index, :);
            residual(group.output_index, :, :) = repmat(fit_residual, numel(group.output_index), 1, 1);
        end
        save([stem '.ft.mat'], 'gc', 'residual', '-v7');
        valid = valid + sum(isfinite(gc(:)));
        total = total + numel(gc);
        if mod(r, 5) == 0 || r == numel(run.record_names)
            fprintf('FIELDTRIP %s %d/%d GC coverage %.6f elapsed %.1fs\n', ...
                setting, r, numel(run.record_names), valid / total, toc);
        end
    end
    report = struct('fieldtrip_commit', commit, 'matlab_release', version('-release'), ...
        'solver', 'FieldTrip bivariate Wilson with mirrored fit-grid endpoints', ...
        'internal_frequency_subdivisions', subdivisions, 'relative_csd_residual_limit', residual_limit, ...
        'max_iterations', iterations, 'native_matrix_helpers', ~isempty(mex_directory), ...
        'gc_coverage', valid / total);
    receipt = fopen(fullfile(output, 'data', ['trgc_fieldtrip_' setting '.json']), 'w');
    fprintf(receipt, '%s\n', jsonencode(report, 'PrettyPrint', true));
    fclose(receipt);
end
end

function [gc, residual] = group_gc(group, residual_limit, subdivisions, iterations)
nf = numel(group.fit_hz);
nt = size(group.auto_a, 2);
f = double(group.fit_hz(:)');
f = f - f(1);
fit_axis = linspace(f(1), f(end), subdivisions * (nf - 1) + 1);
cross = reshape(group.cross_ab, 1, nf, []);
csd = cat(1, reshape(group.auto_a, 1, nf, []), conj(cross), cross, reshape(group.auto_b, 1, nf, []));
csd(:, [1,end], :) = real(csd(:, [1,end], :));
raw = nan(2, nf, 2 * nt);
residual = nan(1, 2 * nt);
batch_size = 16;
for first = 1:batch_size:2 * nt
    indices = first:min(first + batch_size - 1, 2 * nt);
    target = csd(:, :, indices);
    interpolated = interp1(f, reshape(permute(target, [2, 1, 3]), nf, []), fit_axis, 'linear');
    interpolated = permute(reshape(interpolated, numel(fit_axis), 4, []), [2, 1, 3]);
    [fit, err] = factorization(fit_axis, interpolated, iterations);
    fit = fit(:, 1:subdivisions:end, :);
    usable = all(isfinite(fit), [1, 2]) & reshape(isfinite(err) & err <= residual_limit, 1, 1, []);
    fit(:, :, ~usable) = nan;
    raw(:, :, indices) = fit;
    residual(indices) = err;
end
gc = permute(reshape(raw, 2, nf, nt, 2), [4, 1, 2, 3]);
residual = reshape(residual, 1, nt, 2);
end

function [gc, err] = factorization(f, target, iterations)
nf = numel(f);
n = size(target, 3);
spectrum = complex(zeros(2 * n, 2 * n, nf));
for index = 1:n
    pair = 2 * index - 1:2 * index;
    block = reshape(target(:, :, index), 2, 2, nf);
    % Match FieldTrip's two-sided weighting at the virtual DC and Nyquist bins.
    block(:, :, [1,end]) = 0.5 * block(:, :, [1,end]);
    spectrum(pair, pair, :) = block;
end
[~, transfer, noise, model_csd] = evalc('lfptp_trgc_wilson(spectrum, f, n, iterations)');
rows = 4 * n;
factored = permute(reshape(model_csd, 4, n, nf), [1, 3, 2]);
err = vecnorm(reshape(factored - target, 4 * nf, n)) ./ vecnorm(reshape(target, 4 * nf, n));
score = ft_connectivity_granger(reshape(transfer, 1, rows, nf), ...
    reshape(noise, 1, rows, 1), reshape(model_csd, 1, rows, nf), ...
    'method', 'granger', 'dimord', 'rpt_chancmb_freq');
% FieldTrip stores each four-row block as AA, B-to-A, A-to-B, BB.
score = reshape(score, 4, n, nf);
gc = permute(score([3, 2], :, :), [1, 3, 2]);
end

function remove_solver(solver)
rmpath(solver);
rmdir(solver, 's');
end
