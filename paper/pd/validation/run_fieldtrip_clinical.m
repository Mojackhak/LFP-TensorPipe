function run_fieldtrip_clinical(fieldtrip_root, output_dir, fieldtrip_commit, mode, workers, brainstorm_root, brainstorm_commit)
% Run FieldTrip and Brainstorm Build Tensor comparators on clinical records.
%
% Modes:
%   'fieldtrip'  - Raw Power, SpecParam (fixed, 1-80 Hz fit / 2-75 Hz score),
%                  Coh, |imCoh|, PLV, wPLI, PSI, TRGC
%   'brainstorm' - ciPLV, PLI (Morlet via Brainstorm morlet_transform;
%                  Multitaper via FieldTrip DPSS + Brainstorm bst_phase_sync)

if nargin < 5 || isempty(workers)
    workers = 6;
end

addpath(fieldtrip_root);
global ft_default
ft_default.trackusage = false;
ft_default.showcallinfo = 'no';
ft_defaults;

protocol = jsondecode(fileread(fullfile(output_dir, 'data', 'protocol.json')));
settings = protocol.settings;
records = protocol.records;

if strcmp(mode, 'brainstorm')
    run_brainstorm_clinical(output_dir, fieldtrip_commit, brainstorm_root, brainstorm_commit, settings, records);
    return;
end

spectral_only = strcmp(mode, 'fieldtrip_spectral');
if ~strcmp(mode, 'fieldtrip') && ~spectral_only
    error('Unknown mode: %s', mode);
end

addpath(fullfile(fieldtrip_root, 'specest'));
assert(exist('fmincon', 'file') == 2, 'FieldTrip SpecParam requires Optimization Toolbox (fmincon).');

% Prepare TRGC Wilson solver sandbox with native 2x2 MEX helpers when available
ft_hastoolbox('connectivity', 1);
solver = tempname;
mkdir(fullfile(solver, 'private'));
bridge = fullfile(fileparts(mfilename('fullpath')), 'fieldtrip', 'lfptp_trgc_wilson.m');
copyfile(bridge, solver);
copyfile(fullfile(fieldtrip_root, 'connectivity', 'private', '*.m'), fullfile(solver, 'private'));
mex_candidates = {fullfile(fieldtrip_root, 'private'), fullfile(fieldtrip_root, 'connectivity', 'private')};
mex_loaded = false;
for c_i = 1:numel(mex_candidates)
    cand = mex_candidates{c_i};
    if isfile(fullfile(cand, ['inv2x2.' mexext]))
        for helper = ["det2x2", "inv2x2", "mtimes2x2"]
            src_mex = fullfile(cand, char(helper) + "." + mexext);
            if isfile(src_mex)
                copyfile(src_mex, fullfile(solver, 'private'));
            end
        end
        mex_loaded = true;
        break;
    end
end
addpath(solver, '-begin');
cleanup_solver = onCleanup(@() remove_dir_safe(solver)); %#ok<NASGU>

if workers > 1
    pool = gcp('nocreate');
    if isempty(pool)
        cluster = parcluster('Processes');
        job_dir = fullfile(output_dir, 'data', 'matlab_jobs');
        if ~isfolder(job_dir)
            mkdir(job_dir);
        end
        cluster.JobStorageLocation = job_dir;
        parpool(cluster, workers);
    end
end

out_dir = fullfile(output_dir, 'data', 'fieldtrip');
if ~isfolder(out_dir)
    mkdir(out_dir);
end

batch_size = 16;
checks = struct();
checks.fieldtrip_version = ft_version;
checks.fieldtrip_commit = fieldtrip_commit;
checks.matlab_release = version('-release');
checks.trgc_mex_loaded = mex_loaded;
checks.records = struct();

for s_idx = 1:numel(settings)
    sid = settings(s_idx).setting_id;
    for r_idx = 1:numel(records)
        rec_id = records(r_idx).record_id;
        t0 = tic;
        wave = load(fullfile(output_dir, 'data', 'waveforms', [rec_id '.mat']));
        des = load(fullfile(output_dir, 'data', 'designs', [sid '_' rec_id '.mat']));
        raw = wave.data;
        impulse = wave.impulse;
        probe_times = double(wave.probe_times(:)');
        sfreq = double(des.sfreq);
        centers = double(des.centers(:)');
        times_s = double(des.times_s(:)');
        freqs_main = double(des.frequencies_main(:)');
        freqs_sp = double(des.frequencies_sp(:)');
        n_ch = numel(raw.label);
        pair_idx = double(des.pair_indices_1based);
        n_pairs = size(pair_idx, 1);
        n_t = numel(centers);
        n_f = numel(freqs_main);
        pair_cmb = cell(n_pairs, 2);
        for p_i = 1:n_pairs
            pair_cmb{p_i, 1} = raw.label{pair_idx(p_i, 1)};
            pair_cmb{p_i, 2} = raw.label{pair_idx(p_i, 2)};
        end

        % 1) Raw Power (2-75 Hz) with impulse energy calibration
        cfg_rp = make_tfr_cfg(des.method, freqs_main, times_s, double(des.cycles_main(:)'), ...
            double(des.windows_main(:)'), double(des.bandwidth_product), 'pow', raw.time{1});
        est_rp = ft_freqanalysis(cfg_rp, raw);
        check_grid(est_rp, freqs_main, times_s);
        cfg_rp_p = make_tfr_cfg(des.method, freqs_main, probe_times, double(des.cycles_main(:)'), ...
            double(des.windows_main(:)'), double(des.bandwidth_product), 'pow', impulse.time{1});
        probe_rp = ft_freqanalysis(cfg_rp_p, impulse);
        check_grid(probe_rp, freqs_main, probe_times);
        assert(all(isfinite(probe_rp.powspctrm(:))), 'FieldTrip Raw Power impulse probe contains NaNs.');
        scale_rp = (2 / sfreq) ./ reshape(sum(probe_rp.powspctrm, 3), [], 1);
        raw_power_psd = est_rp.powspctrm .* reshape(scale_rp, 1, [], 1);

        % 2) SpecParam fixed (1-80 Hz fit -> 2-75 Hz output)
        cfg_sp = make_tfr_cfg(des.method, freqs_sp, times_s, double(des.cycles_sp(:)'), ...
            double(des.windows_sp(:)'), double(des.bandwidth_product), 'pow', raw.time{1});
        est_sp = ft_freqanalysis(cfg_sp, raw);
        check_grid(est_sp, freqs_sp, times_s);
        cfg_sp_p = make_tfr_cfg(des.method, freqs_sp, probe_times, double(des.cycles_sp(:)'), ...
            double(des.windows_sp(:)'), double(des.bandwidth_product), 'pow', impulse.time{1});
        probe_sp = ft_freqanalysis(cfg_sp_p, impulse);
        check_grid(probe_sp, freqs_sp, probe_times);
        assert(all(isfinite(probe_sp.powspctrm(:))), 'FieldTrip SpecParam impulse probe contains NaNs.');
        scale_sp = (2 / sfreq) ./ reshape(sum(probe_sp.powspctrm, 3), [], 1);
        sp_psd = est_sp.powspctrm .* reshape(scale_sp, 1, [], 1);

        score_bins = freqs_sp >= 2 & freqs_sp <= 75;
        qc_thresh = double(des.specparam_qc_threshold);
        sp_opts = struct( ...
            'freq_range', [1 80], ...
            'peak_width_limits', double(des.specparam_peak_width_limits(:)'), ...
            'max_peaks', double(des.specparam_max_n_peaks), ...
            'min_peak_height', double(des.specparam_min_peak_height), ...
            'peak_threshold', double(des.specparam_peak_threshold), ...
            'aperiodic_mode', 'fixed', ...
            'power_line', 'inf', ...
            'peak_type', 'gaussian');
        mask_sp = logical(des.mask_specparam);
        if size(mask_sp, 1) ~= n_ch
            mask_sp = reshape(mask_sp, n_ch, n_t);
        end
        per_cells = cell(n_ch, 1);
        par_cells = cell(n_ch, 1);
        r2_cells = cell(n_ch, 1);
        qc_cells = cell(n_ch, 1);
        parfor (ch_i = 1:n_ch, workers * (workers > 1))
            [per_cells{ch_i}, par_cells{ch_i}, r2_cells{ch_i}, qc_cells{ch_i}] = ...
                fit_specparam_channel(squeeze(sp_psd(ch_i, :, :)), mask_sp(ch_i, :), ...
                    freqs_sp, score_bins, sp_opts, qc_thresh);
        end
        specparam_periodic_db = cat(1, per_cells{:});
        specparam_params = cat(1, par_cells{:});
        specparam_r_squared = cat(1, r2_cells{:});
        specparam_qc_pass = cat(1, qc_cells{:});

        if spectral_only
            mat_path = fullfile(out_dir, [sid '_' rec_id '.mat']);
            prev = load(mat_path, 'coh', 'imcoh_abs', 'plv', 'wpli', 'psi', 'trgc');
            coh = prev.coh;
            imcoh_abs = prev.imcoh_abs;
            plv = prev.plv;
            wpli = prev.wpli;
            psi = prev.psi;
            trgc = prev.trgc;
            save(mat_path, ...
                'raw_power_psd', 'scale_rp', ...
                'specparam_periodic_db', 'specparam_params', 'specparam_r_squared', 'specparam_qc_pass', ...
                'coh', 'imcoh_abs', 'plv', 'wpli', 'psi', 'trgc', '-v7');
            fprintf('FieldTrip spectral %s %s done in %.1fs (qc_pass=%.1f%%)\n', ...
                sid, rec_id, toc(t0), 100 * mean(specparam_qc_pass(mask_sp)));
            continue;
        end

        % 3) Undirected connectivity (Coh, |imCoh|, PLV, wPLI) + PSI + forward/rev CSD for TRGC
        coh = nan(n_pairs, n_f, n_t);
        imcoh_abs = nan(n_pairs, n_f, n_t);
        plv = nan(n_pairs, n_f, n_t);
        wpli = nan(n_pairs, n_f, n_t);
        psi = nan(n_pairs, 2, n_t);
        conn_avg = double(des.conn_averaging_radii(:)');
        conn_sup = double(des.conn_support_radii(:)');
        psi_avg = double(des.psi_averaging_radii(:)');
        psi_sup = double(des.psi_support_radii(:)');
        psi_low_idx = double(des.psi_band_low_1based(:)');
        psi_high_idx = double(des.psi_band_high_1based(:)');
        psi_needed = unique([psi_low_idx, psi_high_idx]);
        psi_pow_a = nan(n_pairs, numel(psi_needed), numel(raw.time{1}));
        psi_pow_b = nan(n_pairs, numel(psi_needed), numel(raw.time{1}));
        psi_cross = complex(nan(n_pairs, numel(psi_needed), numel(raw.time{1})));

        % Time-reversed raw for native FieldTrip TRGC
        raw_rev = raw;
        raw_rev.trial{1} = fliplr(raw.trial{1});
        n_samples = numel(raw.time{1});
        trgc_groups = des.trgc_groups;
        if ~iscell(trgc_groups)
            trgc_groups = {trgc_groups};
        end
        n_grp = numel(trgc_groups);
        mask_conn = logical(des.mask_conn);
        if n_pairs == 1 && ndims(mask_conn) == 2
            mask_conn = reshape(mask_conn, 1, n_f, n_t);
        end
        mask_psi = logical(des.mask_psi);
        if n_pairs == 1 && ndims(mask_psi) == 2
            mask_psi = reshape(mask_psi, 1, 2, n_t);
        end
        mask_trgc = logical(des.mask_trgc);
        if n_pairs == 1 && ndims(mask_trgc) == 2
            mask_trgc = reshape(mask_trgc, 1, n_f, n_t);
        end
        % Pre-allocate group CSDs per pair on active TRGC columns
        pair_active_cols = cell(n_pairs, n_grp);
        pair_grp_csds = cell(n_pairs, n_grp);
        for p_i = 1:n_pairs
            for g_i = 1:n_grp
                grp = trgc_groups{g_i};
                group_mask = reshape(mask_trgc(p_i, double(grp.output_index), :), [], n_t);
                radius = double(grp.input_radius);
                active_cols = find(any(group_mask, 1) & centers >= radius & centers < n_samples - radius);
                pair_active_cols{p_i, g_i} = active_cols;
                nf_g = numel(grp.fit_index);
                pair_grp_csds{p_i, g_i} = struct( ...
                    'auto_a', nan(nf_g, numel(active_cols), 2), ...
                    'auto_b', nan(nf_g, numel(active_cols), 2), ...
                    'cross_ab', complex(nan(nf_g, numel(active_cols), 2)));
            end
        end

        undir_max_check = zeros(1, 4);
        for first = 1:batch_size:n_f
            indices = first:min(first + batch_size - 1, n_f);
            cfg_c = make_tfr_cfg(des.method, freqs_main(indices), raw.time{1}, ...
                double(des.cycles_main(indices)), double(des.windows_main(indices)), ...
                double(des.bandwidth_product), 'powandcsd', raw.time{1});
            cfg_c.channelcmb = pair_cmb;
            spec_fwd = ft_freqanalysis(cfg_c, raw);
            check_grid(spec_fwd, cfg_c.foi, cfg_c.toi);
            assert(isequal(spec_fwd.labelcmb, pair_cmb), 'Unexpected FieldTrip pair_cmb order.');
            spec_rev = ft_freqanalysis(cfg_c, raw_rev);
            check_grid(spec_rev, cfg_c.foi, cfg_c.toi);

            for loc_i = 1:numel(indices)
                f_i = indices(loc_i);
                r_c = conn_avg(f_i);
                s_c = conn_sup(f_i);
                valid_c = (centers - s_c >= 0) & (centers + s_c < n_samples);
                c_valid = centers(valid_c);
                for p_i = 1:n_pairs
                    a_i = pair_idx(p_i, 1);
                    b_i = pair_idx(p_i, 2);
                    pa = reshape(spec_fwd.powspctrm(a_i, loc_i, :), 1, []);
                    pb = reshape(spec_fwd.powspctrm(b_i, loc_i, :), 1, []);
                    cr = reshape(spec_fwd.crsspctrm(p_i, loc_i, :), 1, []);
                    valid_p = valid_c & reshape(mask_conn(p_i, f_i, :), 1, []);
                    c_valid_p = centers(valid_p);
                    if any(valid_p)
                        pa_m = window_mean_1d(pa, c_valid_p, r_c);
                        pb_m = window_mean_1d(pb, c_valid_p, r_c);
                        cr_m = window_mean_1d(cr, c_valid_p, r_c);
                        norm_ab = sqrt(pa_m .* pb_m);
                        coh_v = abs(cr_m) ./ norm_ab;
                        imcoh_v = abs(imag(cr_m)) ./ norm_ab;
                        unit = cr ./ abs(cr);
                        unit(abs(cr) == 0) = 0;
                        plv_v = abs(window_mean_1d(unit, c_valid_p, r_c));
                        wpli_v = abs(imag(cr_m)) ./ window_mean_1d(abs(imag(cr)), c_valid_p, r_c);
                        wpli_v(wpli_v > 1 & wpli_v <= 1 + 1e-10) = 1;
                        coh(p_i, f_i, valid_p) = coh_v;
                        imcoh_abs(p_i, f_i, valid_p) = imcoh_v;
                        plv(p_i, f_i, valid_p) = plv_v;
                        wpli(p_i, f_i, valid_p) = wpli_v;

                        % Spot-check reduction against native ft_connectivityanalysis on pair 1, 20 Hz
                        if p_i == 1 && freqs_main(f_i) == 20
                            probe_pos = round(numel(c_valid_p) / 2);
                            pc = c_valid_p(probe_pos);
                            w_sl = (pc - r_c : pc + r_c) + 1;
                            chk = verify_ft_undirected( ...
                                {raw.label{a_i}; raw.label{b_i}}, 20, pa(w_sl), pb(w_sl), cr(w_sl), ...
                                [coh_v(probe_pos), imcoh_v(probe_pos), plv_v(probe_pos), wpli_v(probe_pos)]);
                            undir_max_check = max(undir_max_check, chk);
                        end
                    end

                    % Save PSI spectra if needed
                    psi_pos = find(psi_needed == f_i, 1);
                    if ~isempty(psi_pos)
                        psi_pow_a(p_i, psi_pos, :) = pa;
                        psi_pow_b(p_i, psi_pos, :) = pb;
                        psi_cross(p_i, psi_pos, :) = cr;
                    end

                    % Populate TRGC forward & reversed CSDs
                    pa_r = reshape(spec_rev.powspctrm(a_i, loc_i, :), 1, []);
                    pb_r = reshape(spec_rev.powspctrm(b_i, loc_i, :), 1, []);
                    cr_r = reshape(spec_rev.crsspctrm(p_i, loc_i, :), 1, []);
                    for g_i = 1:n_grp
                        active_cols = pair_active_cols{p_i, g_i};
                        if isempty(active_cols)
                            continue;
                        end
                        c_fwd = centers(active_cols);
                        c_rev = (n_samples - 1) - c_fwd;
                        fit_idx = double(trgc_groups{g_i}.fit_index(:)');
                        pos_g = find(fit_idx == f_i, 1);
                        if ~isempty(pos_g)
                                rg = double(trgc_groups{g_i}.analysis_radius);
                                pair_grp_csds{p_i, g_i}.auto_a(pos_g, :, 1) = 1e12 * window_mean_1d(pa, c_fwd, rg);
                                pair_grp_csds{p_i, g_i}.auto_b(pos_g, :, 1) = 1e12 * window_mean_1d(pb, c_fwd, rg);
                                pair_grp_csds{p_i, g_i}.cross_ab(pos_g, :, 1) = 1e12 * window_mean_1d(cr, c_fwd, rg);
                                pair_grp_csds{p_i, g_i}.auto_a(pos_g, :, 2) = 1e12 * window_mean_1d(pa_r, c_rev, rg);
                                pair_grp_csds{p_i, g_i}.auto_b(pos_g, :, 2) = 1e12 * window_mean_1d(pb_r, c_rev, rg);
                                pair_grp_csds{p_i, g_i}.cross_ab(pos_g, :, 2) = 1e12 * window_mean_1d(cr_r, c_rev, rg);
                        end
                    end
                end
            end
        end

        % 4) PSI via native ft_connectivityanalysis
        psi_opts = struct('method', 'psi', 'bandwidth', 0, 'normalize', 'no', 'feedback', 'none');
        psi_band_lists = {psi_low_idx, psi_high_idx};
        psi_max_check = 0;
        for b_i = 1:2
            b_freqs = psi_band_lists{b_i};
            [~, loc_psi] = ismember(b_freqs, psi_needed);
            r_b = psi_avg(b_i);
            s_b = psi_sup(b_i);
            valid_b = (centers - s_b >= 0) & (centers + s_b < n_samples);
            c_b = centers(valid_b);
            for p_i = 1:n_pairs
                valid_bp = valid_b & reshape(mask_psi(p_i, b_i, :), 1, []);
                if ~any(valid_bp)
                    continue;
                end
                c_bp = centers(valid_bp);
                pa_b = window_mean_2d(reshape(psi_pow_a(p_i, loc_psi, :), numel(loc_psi), []), c_bp, r_b);
                pb_b = window_mean_2d(reshape(psi_pow_b(p_i, loc_psi, :), numel(loc_psi), []), c_bp, r_b);
                cr_b = window_mean_2d(reshape(psi_cross(p_i, loc_psi, :), numel(loc_psi), []), c_bp, r_b);
                ok = all(isfinite(cr_b) & isfinite(pa_b) & isfinite(pb_b) & pa_b > 0 & pb_b > 0, 1);
                if ~any(ok)
                    continue;
                end
                avg_s = struct('label', {{pair_cmb{p_i, 1}; pair_cmb{p_i, 2}}}, ...
                    'freq', freqs_main(b_freqs), 'time', c_bp(ok) / sfreq, ...
                    'dimord', 'chan_chan_freq_time');
                avg_s.crsspctrm = zeros(2, 2, numel(b_freqs), nnz(ok));
                avg_s.crsspctrm(1, 1, :, :) = pa_b(:, ok);
                avg_s.crsspctrm(2, 2, :, :) = pb_b(:, ok);
                avg_s.crsspctrm(1, 2, :, :) = cr_b(:, ok);
                avg_s.crsspctrm(2, 1, :, :) = conj(cr_b(:, ok));
                res_psi = ft_connectivityanalysis(psi_opts, avg_s);
                fwd_psi = reshape(sum(res_psi.psispctrm(1, 2, 1:end-1, :), 3), 1, []);
                valid_cols_idx = find(valid_bp);
                psi(p_i, b_i, valid_cols_idx(ok)) = fwd_psi;
                if p_i == 1
                    cohy = cr_b(:, ok) ./ sqrt(pa_b(:, ok) .* pb_b(:, ok));
                    direct = sum(imag(conj(cohy(1:end-1, :)) .* cohy(2:end, :)), 1);
                    psi_max_check = max(psi_max_check, max(abs(fwd_psi - direct)));
                end
            end
        end
        assert(psi_max_check <= 1e-12, 'FieldTrip PSI check failed.');

        % 5) TRGC via FieldTrip bivariate Wilson + ft_connectivity_granger (parallel over pairs)
        trgc = nan(n_pairs, n_f, n_t);
        trgc_cells = cell(n_pairs, 1);
        trgc_cov = zeros(n_pairs, 1);
        residual_limit = 1e-3;
        subdivisions = 4;
        iterations = 20;
        parfor (p_i = 1:n_pairs, workers * (workers > 1))
            pair_trgc = nan(n_f, n_t);
            eligible_count = 0;
            for g_i = 1:n_grp
                active_cols = pair_active_cols{p_i, g_i};
                if isempty(active_cols)
                    continue;
                end
                grp_meta = trgc_groups{g_i};
                csd_s = pair_grp_csds{p_i, g_i};
                [fit_gc, ~] = group_gc_wilson( ...
                    double(grp_meta.fit_hz(:)'), csd_s.auto_a, csd_s.auto_b, csd_s.cross_ab, ...
                    residual_limit, subdivisions, iterations);
                gc_p = fit_gc(:, :, double(grp_meta.keep_index(:)'), :);
                output_idx = double(grp_meta.output_index(:)');
                contrast = reshape( ...
                    (gc_p(1, 1, :, :) - gc_p(1, 2, :, :)) - (gc_p(2, 1, :, :) - gc_p(2, 2, :, :)), ...
                    numel(output_idx), numel(active_cols));
                valid_cells = reshape(mask_trgc(p_i, output_idx, active_cols), size(contrast));
                contrast(~valid_cells) = nan;
                pair_trgc(output_idx, active_cols) = contrast;
                eligible_count = eligible_count + nnz(valid_cells);
            end
            if eligible_count
                trgc_cov(p_i) = nnz(isfinite(pair_trgc)) / eligible_count;
            end
            trgc_cells{p_i} = pair_trgc;
        end
        for p_i = 1:n_pairs
            trgc(p_i, :, :) = trgc_cells{p_i};
        end

        save(fullfile(out_dir, [sid '_' rec_id '.mat']), ...
            'raw_power_psd', 'scale_rp', ...
            'specparam_periodic_db', 'specparam_params', 'specparam_r_squared', 'specparam_qc_pass', ...
            'coh', 'imcoh_abs', 'plv', 'wpli', 'psi', 'trgc', '-v7');

        key = [sid '_' rec_id];
        checks.records.(key) = struct( ...
            'undir_max_check', undir_max_check, ...
            'psi_max_check', psi_max_check, ...
            'trgc_wilson_coverage', mean(trgc_cov), ...
            'elapsed_s', toc(t0));
        fprintf('FieldTrip %s %s done in %.1fs (undir=%.2e, psi=%.2e, trgc_cov=%.4f)\n', ...
            sid, rec_id, toc(t0), max(undir_max_check), psi_max_check, mean(trgc_cov));
    end
end

if ~spectral_only
    fid = fopen(fullfile(output_dir, 'data', 'fieldtrip_checks.json'), 'w');
    fprintf(fid, '%s\n', jsonencode(checks, 'PrettyPrint', true));
    fclose(fid);
end
end


function run_brainstorm_clinical(output_dir, fieldtrip_commit, brainstorm_root, brainstorm_commit, settings, records)
addpath(fullfile(brainstorm_root, 'toolbox', 'connectivity'));
addpath(fullfile(brainstorm_root, 'toolbox', 'timefreq'));
out_dir = fullfile(output_dir, 'data', 'brainstorm');
if ~isfolder(out_dir)
    mkdir(out_dir);
end

batch_size = 16;
checks = struct();
checks.fieldtrip_commit = fieldtrip_commit;
checks.brainstorm_commit = brainstorm_commit;
checks.matlab_release = version('-release');
checks.records = struct();

for s_idx = 1:numel(settings)
    sid = settings(s_idx).setting_id;
    for r_idx = 1:numel(records)
        rec_id = records(r_idx).record_id;
        t0 = tic;
        wave = load(fullfile(output_dir, 'data', 'waveforms', [rec_id '.mat']));
        des = load(fullfile(output_dir, 'data', 'designs', [sid '_' rec_id '.mat']));
        raw = wave.data;
        sfreq = double(des.sfreq);
        times = raw.time{1};
        signals = raw.trial{1};
        centers = double(des.centers(:)');
        freqs = double(des.frequencies_main(:)');
        pair_idx = double(des.pair_indices_1based);
        n_pairs = size(pair_idx, 1);
        n_f = numel(freqs);
        n_t = numel(centers);
        use_morlet = isnan(double(des.bandwidth_product));
        conn_avg = double(des.conn_averaging_radii(:)');
        conn_sup = double(des.conn_support_radii(:)');

        ciplv = nan(n_pairs, n_f, n_t);
        pli = nan(n_pairs, n_f, n_t);
        max_diff = [0, 0];
        kernel_check = [];

        if use_morlet
            signals = signals - mean(signals, 2);
            fwhm = double(des.cycles_main(:)') .* sqrt(2 * log(2)) ./ (pi * freqs);
            kernel_check = check_brainstorm_kernel(freqs, fwhm, sfreq);
            for f_i = 1:n_f
                f = freqs(f_i);
                r_c = conn_avg(f_i);
                k_rad = ceil(3 * fwhm(f_i) * sfreq / sqrt(8 * log(2)));
                s_c = max(conn_sup(f_i), r_c + k_rad);
                valid = (centers - s_c >= 0) & (centers + s_c < numel(times));
                if ~any(valid)
                    continue;
                end
                c_v = centers(valid);
                tf = morlet_transform(signals, times, f, f, fwhm(f_i), 'n');
                for p_i = 1:n_pairs
                    cross = tf(pair_idx(p_i, 1), :) .* conj(tf(pair_idx(p_i, 2), :));
                    phase_m = window_mean_1d(bst_phase_sync('unitphase', cross), c_v, r_c);
                    sign_m = window_mean_1d(bst_phase_sync('lagsign', cross), c_v, r_c);
                    ci_v = abs(bst_phase_sync('ciplv', phase_m, 1));
                    pl_v = abs(bst_phase_sync('pli', sign_m, 1));
                    ciplv(p_i, f_i, valid) = ci_v;
                    pli(p_i, f_i, valid) = pl_v;
                    if p_i == 1 && f == 20 && any(valid)
                        mid = round(numel(c_v) / 2);
                        pc = c_v(mid);
                        w = cross((pc - r_c : pc + r_c) + 1);
                        ph = mean(w ./ abs(w));
                        dir_v = [abs(imag(ph)) / sqrt(1 - real(ph)^2), abs(mean(sign(imag(w))))];
                        diff_v = abs([ci_v(mid), pl_v(mid)] - dir_v);
                        assert(all(isfinite(diff_v) & diff_v <= 1e-10), 'Brainstorm Morlet check failed.');
                        max_diff = max(max_diff, diff_v);
                    end
                end
            end
        else
            pair_cmb = cell(n_pairs, 2);
            for p_i = 1:n_pairs
                pair_cmb{p_i, 1} = raw.label{pair_idx(p_i, 1)};
                pair_cmb{p_i, 2} = raw.label{pair_idx(p_i, 2)};
            end
            for first = 1:batch_size:n_f
                indices = first:min(first + batch_size - 1, n_f);
                cfg_c = make_tfr_cfg(des.method, freqs(indices), times, ...
                    double(des.cycles_main(indices)), double(des.windows_main(indices)), ...
                    double(des.bandwidth_product), 'powandcsd', times);
                cfg_c.channelcmb = pair_cmb;
                spectra = ft_freqanalysis(cfg_c, raw);
                check_grid(spectra, cfg_c.foi, cfg_c.toi);
                for loc_i = 1:numel(indices)
                    f_i = indices(loc_i);
                    r_c = conn_avg(f_i);
                    s_c = conn_sup(f_i);
                    valid = (centers - s_c >= 0) & (centers + s_c < numel(times));
                    if ~any(valid)
                        continue;
                    end
                    c_v = centers(valid);
                    for p_i = 1:n_pairs
                        cross = reshape(spectra.crsspctrm(p_i, loc_i, :), 1, []);
                        phase_m = window_mean_1d(bst_phase_sync('unitphase', cross), c_v, r_c);
                        sign_m = window_mean_1d(bst_phase_sync('lagsign', cross), c_v, r_c);
                        ci_v = abs(bst_phase_sync('ciplv', phase_m, 1));
                        pl_v = abs(bst_phase_sync('pli', sign_m, 1));
                        ciplv(p_i, f_i, valid) = ci_v;
                        pli(p_i, f_i, valid) = pl_v;
                        if p_i == 1 && freqs(f_i) == 20 && any(valid)
                            mid = round(numel(c_v) / 2);
                            pc = c_v(mid);
                            w = cross((pc - r_c : pc + r_c) + 1);
                            ph = mean(w ./ abs(w));
                            dir_v = [abs(imag(ph)) / sqrt(1 - real(ph)^2), abs(mean(sign(imag(w))))];
                            diff_v = abs([ci_v(mid), pl_v(mid)] - dir_v);
                            assert(all(isfinite(diff_v) & diff_v <= 1e-10), 'Brainstorm DPSS check failed.');
                            max_diff = max(max_diff, diff_v);
                        end
                    end
                end
            end
        end

        save(fullfile(out_dir, [sid '_' rec_id '.mat']), 'ciplv', 'pli', '-v7');
        key = [sid '_' rec_id];
        checks.records.(key) = struct('max_same_input_diff', max_diff, 'kernel_check', kernel_check, 'elapsed_s', toc(t0));
        fprintf('Brainstorm %s %s done in %.1fs (max_diff=%.2e)\n', sid, rec_id, toc(t0), max(max_diff));
    end
end

fid = fopen(fullfile(output_dir, 'data', 'brainstorm_checks.json'), 'w');
fprintf(fid, '%s\n', jsonencode(checks, 'PrettyPrint', true));
fclose(fid);
end


function cfg = make_tfr_cfg(method, foi, toi, cycles, windows, product, output, raw_times)
fs = 1 / mean(diff(raw_times));
dur_s = numel(raw_times) / fs;
% Multiple of 10 s guarantees exact integer samples for 250/260/418.4/500 Hz
% and exact 0.5 Hz / 1.0 Hz FFT bins for both wavelet and mtmconvol without
% altering any interior sample.
cfg = struct('output', output, 'foi', foi, 'toi', toi, ...
    'pad', 10 * ceil(dur_s / 10), 'polyremoval', -1, 'verbose', 'no', 'feedback', 'none');
if strcmp(method, 'morlet') || isnan(product)
    cfg.method = 'wavelet';
    cfg.width = cycles;
    cfg.gwidth = 5;
else
    cfg.method = 'mtmconvol';
    cfg.taper = 'dpss';
    cfg.dpsszeromean = 'yes';
    cfg.dpsscenter = 'earlier';
    cfg.t_ftimwin = windows;
    cfg.tapsmofrq = product ./ (2 * cfg.t_ftimwin);
end
end


function [periodic_db, params_out, r_squared, qc_pass] = fit_specparam_channel( ...
    psd, mask_row, frequencies, score_bins, options, qc_threshold)
n_t = size(psd, 2);
periodic_db = nan(1, nnz(score_bins), n_t);
params_out = nan(1, 2, n_t);
r_squared = nan(1, n_t);
qc_pass = false(1, n_t);
valid = logical(mask_row(:)') & all(isfinite(psd) & psd > 0, 1);
if ~any(valid)
    return;
end
spectra = permute(psd(:, valid), [3, 2, 1]);
ft_progress('init', 'none');
[fit_freqs, fits] = ft_specest_fitparametric(spectra, frequencies, options, 'fooof');
ft_progress('close');
assert(isequal(fit_freqs(:), frequencies(:)), 'Unexpected FieldTrip SpecParam frequency grid.');
periodic = reshape([fits.peak_fit], numel(frequencies), []);
parameters = reshape([fits.aperiodic_params], 2, nnz(valid));
quality = [fits.r_squared];
log_ap = log10(reshape([fits.ap_fit], numel(frequencies), []));
parameters(2, :) = parameters(2, :) .* sign(log_ap(1, :) - log_ap(end, :));
fit_valid = isfinite(quality) & quality >= qc_threshold & ...
    all(isfinite(parameters), 1) & all(isfinite(periodic) & periodic > 0, 1);
if any(fit_valid)
    recon = parameters(1, fit_valid) - log10(frequencies(:)) .* parameters(2, fit_valid);
    assert(all(abs(recon - log_ap(:, fit_valid)) < 1e-9, 'all'), ...
        'Aperiodic fixed parameters do not reconstruct ap_fit.');
end
positions = find(valid);
params_out(1, :, positions) = reshape(parameters, 1, 2, nnz(valid));
r_squared(1, positions) = quality;
qc_pass(1, positions) = fit_valid;
if any(fit_valid)
    periodic_db(1, :, positions(fit_valid)) = reshape(10 * log10(periodic(score_bins, fit_valid)), ...
        1, nnz(score_bins), nnz(fit_valid));
end
end


function [gc, residual] = group_gc_wilson(fit_hz, auto_a, auto_b, cross_ab, residual_limit, subdivisions, iterations)
nf = numel(fit_hz);
nt = size(auto_a, 2);
f = double(fit_hz(:)');
f = f - f(1);
fit_axis = linspace(f(1), f(end), subdivisions * (nf - 1) + 1);
cross = reshape(cross_ab, 1, nf, []);
csd = cat(1, reshape(auto_a, 1, nf, []), conj(cross), cross, reshape(auto_b, 1, nf, []));
csd(:, [1, end], :) = real(csd(:, [1, end], :));
raw = nan(2, nf, 2 * nt);
residual = nan(1, 2 * nt);
batch_size = 16;
for first = 1:batch_size:2 * nt
    indices = first:min(first + batch_size - 1, 2 * nt);
    target = csd(:, :, indices);
    finite_mask = all(isfinite(target), [1, 2]);
    if ~any(finite_mask)
        continue;
    end
    sub_idx = indices(finite_mask);
    sub_target = target(:, :, finite_mask);
    interpolated = interp1(f, reshape(permute(sub_target, [2, 1, 3]), nf, []), fit_axis, 'linear');
    interpolated = permute(reshape(interpolated, numel(fit_axis), 4, []), [2, 1, 3]);
    [fit, err] = wilson_factorization(fit_axis, interpolated, iterations);
    fit = fit(:, 1:subdivisions:end, :);
    usable = all(isfinite(fit), [1, 2]) & reshape(isfinite(err) & err <= residual_limit, 1, 1, []);
    fit(:, :, ~usable) = nan;
    raw(:, :, sub_idx) = fit;
    residual(sub_idx) = err;
end
gc = permute(reshape(raw, 2, nf, nt, 2), [4, 1, 2, 3]);
residual = reshape(residual, 1, nt, 2);
end


function [gc, err] = wilson_factorization(f, target, iterations)
nf = numel(f);
n = size(target, 3);
spectrum = complex(zeros(2 * n, 2 * n, nf));
for index = 1:n
    pair = 2 * index - 1:2 * index;
    block = reshape(target(:, :, index), 2, 2, nf);
    block(:, :, [1, end]) = 0.5 * block(:, :, [1, end]);
    spectrum(pair, pair, :) = block;
end
[~, transfer, noise, model_csd] = evalc('lfptp_trgc_wilson(spectrum, f, n, iterations)');
rows = 4 * n;
factored = permute(reshape(model_csd, 4, n, nf), [1, 3, 2]);
err = vecnorm(reshape(factored - target, 4 * nf, n)) ./ vecnorm(reshape(target, 4 * nf, n));
score = ft_connectivity_granger(reshape(transfer, 1, rows, nf), ...
    reshape(noise, 1, rows, 1), reshape(model_csd, 1, rows, nf), ...
    'method', 'granger', 'dimord', 'rpt_chancmb_freq');
score = reshape(score, 4, n, nf);
gc = permute(score([3, 2], :, :), [1, 3, 2]);
end


function diffs = verify_ft_undirected(labels, frequency, a, b, cross, observed)
repeat = struct('label', {labels}, 'freq', frequency, 'dimord', 'rpt_chan_chan_freq');
repeat.crsspctrm = zeros(numel(cross), 2, 2);
repeat.crsspctrm(:, 1, 1) = a(:);
repeat.crsspctrm(:, 2, 2) = b(:);
repeat.crsspctrm(:, 1, 2) = cross(:);
repeat.crsspctrm(:, 2, 1) = conj(cross(:));
opts = {
    struct('method', 'coh', 'complex', 'abs', 'feedback', 'none');
    struct('method', 'coh', 'complex', 'absimag', 'feedback', 'none');
    struct('method', 'plv', 'complex', 'abs', 'feedback', 'none');
    struct('method', 'wpli', 'feedback', 'none')
};
fields = {'cohspctrm', 'cohspctrm', 'plvspctrm', 'wplispctrm'};
diffs = zeros(1, 4);
for i = 1:4
    res = ft_connectivityanalysis(opts{i}, repeat);
    val = res.(fields{i});
    diffs(i) = abs(abs(val(1, 2)) - observed(i));
end
assert(all(diffs <= 1e-10), 'FieldTrip undirected reduction check failed: %s', mat2str(diffs));
end


function checks = check_brainstorm_kernel(frequencies, fwhm, sfreq)
peaks = [16, 25];
for i = 1:2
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


function values = window_mean_1d(spectrum, centers, radius)
n = numel(spectrum);
used = false(1, n);
for k = 1:numel(centers)
    used((centers(k) - radius + 1) : (centers(k) + radius + 1)) = true;
end
nan_orig = ~isfinite(spectrum);
spectrum(nan_orig | ~used) = 0;
prefix = [0, cumsum(spectrum)];
missing_prefix = [0, cumsum(nan_orig & used)];
first = centers - radius + 1;
last = centers + radius + 2;
values = (prefix(last) - prefix(first)) / (2 * radius + 1);
values(missing_prefix(last) ~= missing_prefix(first)) = nan;
end


function values = window_mean_2d(spectra, centers, radius)
n = size(spectra, 2);
used = false(1, n);
for k = 1:numel(centers)
    used((centers(k) - radius + 1) : (centers(k) + radius + 1)) = true;
end
nan_orig = ~isfinite(spectra);
spectra(nan_orig | ~used) = 0;
prefix = [zeros(size(spectra, 1), 1), cumsum(spectra, 2)];
missing_prefix = [zeros(size(spectra, 1), 1), cumsum(nan_orig & used, 2)];
first = centers - radius + 1;
last = centers + radius + 2;
values = (prefix(:, last) - prefix(:, first)) / (2 * radius + 1);
values(missing_prefix(:, last) ~= missing_prefix(:, first)) = nan;
end


function check_grid(result, foi, toi)
assert(numel(result.freq) == numel(foi) && ...
    max(abs(result.freq(:) - foi(:))) < 1e-10, 'Unexpected FieldTrip frequency grid.');
assert(numel(result.time) == numel(toi) && ...
    max(abs(result.time(:) - toi(:))) < 1e-10, 'Unexpected FieldTrip time grid.');
end


function remove_dir_safe(folder)
if isfolder(folder)
    rmpath(folder);
    rmdir(folder, 's');
end
end
