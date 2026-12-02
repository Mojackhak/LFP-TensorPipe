function run_filter_references(root, selectedStage, overwrite)
% Run pinned external implementations on the exact GT input arrays.
if nargin < 2, selectedStage = "all"; end
if nargin < 3, overwrite = false; end
refs = jsondecode(fileread(fullfile(root,'manifest','external_config.json')));
global ft_default
ft_default.trackusage = false;
addpath(refs.fieldtrip);
ft_defaults;
assert(strcmp(which('ft_preprocessing'),fullfile(refs.fieldtrip,'ft_preprocessing.m')));
addpath(genpath(fullfile(refs.cleanline_source,'external','chronux_2_modified')));
addpath(refs.cleanline_source,'-begin');
addpath(refs.removepli_source,'-begin');
assert(strcmp(which('cleanLineNoise'),fullfile(refs.cleanline_source,'cleanLineNoise.m')));
assert(strcmp(which('removePLI'),fullfile(refs.removepli_source,'removePLI.m')));
if license('test','Distrib_Computing_Toolbox') && isempty(gcp('nocreate'))
    parpool('local',4);
end
manifest=readtable(fullfile(root,'manifest','external_inputs.csv'),'TextType','string');
if selectedStage ~= "all", manifest=manifest(manifest.stage==selectedStage,:); end
records=cell(height(manifest),1);
software=struct('fieldtrip',refs.fieldtrip_commit,'cleanline',refs.cleanline_commit,...
    'removepli',refs.removepli_commit,'matlab',version);
for k=1:height(manifest)
    row=manifest(k,:);
    dest=fullfile(root,'external',row.case_id+".mat");
    reuse=false;
    if isfile(dest) && ~overwrite
        old=load(dest,'input_key','software');
        reuse=strcmp(old.input_key,row.input_key) && isequal(old.software,software);
    end
    if ~reuse
        if isfile(dest) && ~overwrite
            error('FilterBenchmark:ReferenceChanged','An existing reference differs for %s. Select overwrite to replace it.',row.case_id);
        end
        source=load(fullfile(root,row.input_file));
        result=struct('input_key',source.input_key,'software',software);
        data=source.data;
        switch row.stage
            case "f1"
                for method=["firws","but"]
                    for name=["x","white","impulse"]
                        if name=="x", signal=data.trial{1}; else, signal=source.(name); end
                        result.(method+"_"+name)=run_ft(data,signal,method);
                    end
                end
            case "f2"
                for method=["ft_bs","ft_dft_zero","ft_dft_neighbour","mat_cleanline"]
                    start=tic;
                    if method=="mat_cleanline"
                        result.(method)=original_cleanline(data.trial{1},data.fsample);
                    else
                        result.(method)=run_ft(data,data.trial{1},method);
                    end
                    result.timing.(method)=toc(start);
                end
            case "f3"
                result.firws_x=run_ft(data,data.trial{1},"firws_notch");
                result.firws_s=run_ft(data,source.s,"firws_notch");
            case "f4"
                x=data.trial{1};
                result.mat_cleanline=original_cleanline(x,data.fsample);
                result.mat_removepli=zeros(size(x));
                for c=1:size(x,1)
                    result.mat_removepli(c,:)=removePLI(x(c,:)*1000,data.fsample,3,...
                        [50,.2,1],[.1,4,1],1,50)/1000 + mean(x(c,:));
                end
        end
        temp=string(tempname(fullfile(root,'external')))+".mat";
        save(temp,'-struct','result','-v7');
        preserve_file(dest);
        movefile(temp,dest);
    end
    records{k}=struct('case_id',row.case_id,'stage',row.stage,'input_key',row.input_key,...
        'output_file',"external/"+row.case_id+".mat",'fieldtrip',string(software.fieldtrip),...
        'cleanline',string(software.cleanline),'removepli',string(software.removepli),'matlab',string(software.matlab));
    if mod(k,10)==0 || k==height(manifest)
        fprintf('External Filter references %d/%d (%s)\n',k,height(manifest),row.case_id);
    end
end
receipt=struct2table(vertcat(records{:}));
name="external_outputs.csv";
if selectedStage~="all", name="external_outputs_"+selectedStage+".csv"; end
receiptPath=fullfile(root,'manifest',name);
if ~isfile(receiptPath) || ~isequal(readtable(receiptPath,'TextType','string'),receipt)
    preserve_file(receiptPath);
    writetable(receipt,receiptPath);
end
end

function preserve_file(path)
if isfile(path)
    quote=char(39);
    escaped=strrep(char(path),quote,[quote char(34) quote char(34) quote]);
    [code,message]=system(['/usr/bin/trash ' quote escaped quote]);
    assert(code==0,'Could not preserve old reference: %s',message);
end
end

function y=run_ft(data,x,method)
data.trial={x};
data.label=data.label(1:size(x,1));
cfg=struct('feedback','no');
if any(method==["firws","firws_notch"])
    cfg.hpfilter='yes'; cfg.hpfilttype='firws'; cfg.hpfreq=.5; cfg.hpfiltdf=1;
    cfg.hpfiltdir='onepass-zerophase'; cfg.hpfiltwintype='hamming';
    cfg.lpfilter='yes'; cfg.lpfilttype='firws'; cfg.lpfreq=225; cfg.lpfiltdf=50;
    cfg.lpfiltdir='onepass-zerophase'; cfg.lpfiltwintype='hamming';
end
if method=="but"
    cfg.bpfilter='yes'; cfg.bpfreq=[1 200]; cfg.bpfilttype='but';
end
if any(method==["ft_bs","firws_notch"])
    centers=[50;100;150];
    cfg.bsfilter='yes'; cfg.bsfreq=[centers-.75 centers+.75];
    cfg.bsfilttype='firws'; cfg.bsfiltdir='onepass-zerophase'; cfg.bsfiltdf=.5;
    cfg.bsfiltwintype='hamming';
end
if startsWith(method,"ft_dft")
    cfg.dftfilter='yes'; cfg.dftfreq=[50 100 150];
    if method=="ft_dft_zero", cfg.dftreplace='zero'; else, cfg.dftreplace='neighbour'; end
end
cfg.usefftfilt='yes';
evalc('out=ft_preprocessing(cfg,data);');
y=out.trial{1};
end

function y=original_cleanline(x,fs)
signal=struct('data',x,'srate',fs);
p=struct('lineNoiseChannels',1:size(x,1),'Fs',fs,'lineFrequencies',[50 100 150],...
    'p',.01,'fScanBandWidth',1,'taperBandWidth',2,'taperWindowSize',4,...
    'taperWindowStep',2,'tau',100,'pad',2,'fPassBand',[0 fs/2],'maximumIterations',10);
out=cleanLineNoise(signal,p);
y=out.data;
end
