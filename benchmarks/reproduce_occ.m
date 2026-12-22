function [R,comparison] = reproduce_occ(dataDir,outDir,variant,datasets,splitMode,seeds)
%REPRODUCE_OCC Re-run one benchmark variant from the repository root.
%   The optional second output compares scores to published means.
%   Results have six columns per row and one row per dataset, in order.
%   Passing an empty output directory disables saving per-fold records.
%   A cell array of dataset names can override the default study list.
%   Pass [] for the full suite and 'recorded' as the fifth argument
%   to share fixed row indices across runtimes. Optional argument six
%   lists split seeds, e.g. [1 23 347 811 1559]. The learner seed stays 1.
if nargin<6, seeds=1; end
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
if numel(unique(seeds))~=numel(seeds), error('Replay:Duplicate','Use distinct seeds.'); end
if nargin<5, splitMode='native'; end
if nargin<1, dataDir='prepared'; end
if nargin<2, outDir='runs'; end
if nargin<3, variant='native'; end
variant = validatestring(variant,{'native','eauto','fast','tuned','enhance','ensemble','v4','ev4','strict','estrict','v5','ev5','strict5','estrict5','strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6','order','feature','both','soft11','esoft11','soft12','esoft12','soft13','esoft13'});
requested=variant;
useV13=strcmp(variant(end-1:end),'13');
useV12=useV13 || strcmp(variant(end-1:end),'12');
useV11=useV12 || strcmp(variant(end-1:end),'11');
if useV11, variant=[variant(1:end-2) '10']; end
switch variant
    case {'order','feature','both'}
        names = {'emotions','scene','yeast','birds','genbase','medical'};
        opts = struct('orderBoost',.65*~strcmp(variant,'feature'), ...
            'conditionalWeight',.65*~strcmp(variant,'order'));
    case {'enhance','ensemble','v4','ev4','strict','estrict','v5','ev5','strict5','estrict5','strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6'}
        opts = struct('enhance',true,'ensemble',any(strcmp(variant,{'ensemble','ev4','estrict','ev5','estrict5','estrict6','estrict7','esoft7','esoft8','esoft9','esoft10','equick6'})));
        if any(strcmp(variant,{'v4','ev4','strict','estrict','v5','ev5','strict5','estrict5','strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6'})), opts.v4 = true; end
        if any(strcmp(variant,{'v5','ev5','strict5','estrict5','strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6'})), opts.v5 = true; end
        if any(strcmp(variant,{'strict','estrict','strict5','estrict5','strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6'})), opts.shared = false; end
        if any(strcmp(variant,{'strict6','estrict6','strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10','quick6','equick6'})), opts.v6 = true; end
        if any(strcmp(variant,{'strict7','estrict7','soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10'})), opts.v7 = true; end
        if any(strcmp(variant,{'quick6','equick6'})), opts.nodeMargin=false; end
        names = {'emotions','scene','yeast','birds','genbase','medical','enron','languagelog','rcv1s1','bibtex','corel16k1','corel5k','delicious'};
        if any(strcmp(variant,{'soft7','esoft7','soft8','esoft8','soft9','esoft9','soft10','esoft10'})), opts.softParents = true; end
        if any(strcmp(variant,{'soft8','esoft8','soft9','esoft9','soft10','esoft10'})), opts.v8 = true; end
        if any(strcmp(variant,{'soft9','esoft9','soft10','esoft10'})), opts.v9 = true; end
        if any(strcmp(variant,{'soft10','esoft10'})), opts.v10 = true; end
    case 'native'
        opts = struct();
        names = {'emotions','scene','yeast','birds','genbase','medical','enron','languagelog','rcv1s1','bibtex','corel16k1','corel5k','delicious'};
    case 'eauto'
        opts = struct('ensemble',true);
        names = {'emotions','scene','yeast','birds','genbase','medical','enron'};
    case 'fast'
        opts = struct('solver','ridge','M',.3);
        names = {'emotions','scene','yeast','birds','genbase','medical','enron','languagelog','rcv1s1','bibtex','corel16k1','corel5k','delicious'};
    case 'tuned'
        opts = struct('solver','ridge','M',.3,'calibrate',true);
        names = {'emotions','scene','yeast','birds','genbase','medical','enron','languagelog','rcv1s1','bibtex','corel16k1','corel5k','delicious'};
end
if nargin>=4 && ~isempty(datasets), names=datasets; end
if useV11, opts.v11=true; end
if useV12, opts.v12=true; end
if useV13, opts.v13=true; end
variant=requested;
if ~isempty(outDir), outDir=fullfile(outDir,['oCC_' variant]); end
R = zeros(numel(names),6);
for i=1:numel(names)
    rows=zeros(5*numel(seeds),6);
    for j=1:numel(seeds)
        rows(5*(j-1)+(1:5),:) = benchmark_occ(dataDir,names{i},seeds(j),opts,1:5,outDir,splitMode);
    end
    R(i,:) = mean(rows,1);
    fprintf('%-14s %.6f %.6f %.6f %.6f %.4f %.4f\n', names{i},R(i,:));
end
if nargout>1
    method = 'oCC';
    if isfield(opts,'ensemble') && opts.ensemble, method = 'EoCC'; end
    comparison = compare_paper(R,names,method);
end
end
