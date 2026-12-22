function occ_test_v9()
%OCC_TEST_V9 Check cached calibration and prevalence correction.
state = rng;
guard = onCleanup(@() rng(state));
rng(492,'twister');
r = struct('bonus',0,'threshold',.3,'exponent',0);
n = 80;
j = 1:n;
Y = [j<=20; j>20; true(1,n); false(1,n)];
prior = mean(Y,2);
S = [.31*ones(1,n); .29*ones(1,n); ones(1,n); zeros(1,n)];
S(1,1:20) = .9;
S(2,1:20) = .1;
a = occ_prevalence_v9(S,Y,prior,false,r,[],[]);
expected = [.16*60/110; -.04*60/70; 0; 0];
assert(max(abs(a.cutoffShift-expected))<1e-14);
assert(isequal(S>=r.threshold+a.cutoffShift,Y));
b = occ_prevalence_v9(S(:,1:29),Y(:,1:29),prior,false,r,[],[]);
assert(~isfield(b,'cutoffShift'));
b = occ_prevalence_v9(S,Y,0*prior,false,r,[],[]);
assert(~isfield(b,'cutoffShift'));
b = occ_prevalence_v9(zeros(257,n),false(257,n),ones(257,1),false,r,[],[]);
assert(~isfield(b,'cutoffShift'));

% Compare the cached search against the original decoder, including
% empty sets, ties and the forced top-label fallback.
fit = repmat([0 0 0;1 1 0;1 1 0;0 1 0;1 0 0],20,1);
[sets,support] = occ_templates(fit);
prior = mean(fit,1)';
for force=[false true]
    for allow=[false true]
        for bonus=[0 .01]
            r.allowEmpty = allow;
            r.bonus = bonus;
            for k=1:4
                S = randi(6,3,n)/10;
                S(3,:) = 0;
                Y = S>.35;
                u = occ_template_guard(S,Y,prior,force,r,fit);
                v = occ_template_guard(S,Y,prior,force,r,[],sets,support);
                assert(isequaln(u,v));
            end
        end
    end
end

% Calibration can change only model-level thresholds. Check that
% strict parent and feature budgets hold in both sampling regimes.
X = randn(320,17);
Y = [X(:,1:4)>0 X(:,1)>.6 true(320,1) false(320,1)]';
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'softParents',true,'v8',true,'v9',true,'M',.4,'k',.3,'m',4,'seed',33);
for e=[false true]
    before = rng;
    m = oCC_train(X,Y,o,e);
    assert(isequal(before,rng) && ~m.options.shared);
    for k=1:numel(m.chains)
        q = m.chains{k};
        assert(q.v9 && q.v8 && q.softParents);
        assert(all(cellfun(@numel,q.features)<=round(o.M*numel(q.columns))));
        assert(all(cellfun(@numel,q.parents)<=round(o.k*size(Y,1))));
    end
    c = m.calibration;
    assert(all(c.cutoffShift(6:7)==0));
    assert(all(c.cutoffShift<.16 & c.cutoffShift>-.04));
    base = occ_rule(c,mean(Y,2),c.force,0);
    assert(all(c.offset(1:5)<=.5*base.offset(1:5)));
    assert(max(abs(c.offset(1:5)+c.cutoffShift(1:5)-base.offset(1:5)))<1e-14);
    B = X(1:39,:);
    [P,U] = oCC_predict(m,B,39);
    [Q,V] = oCC_predict(oCC_pack(m,'compact'),B,8,'sparse');
    assert(isequal(P,full(Q)) && max(abs(U(:)-V(:)))<1e-9);
    assert(isequal(P,double(U>=0)) && all(P(6,:)) && ~any(P(7,:)));
end
o.per_N = 1;
m = oCC_train(X,Y,o,true);
assert(~isfield(m.calibration,'cutoffShift'));
failed = false;
try
    o.v8=false;
    oCC_train(X,Y,o);
catch err
    failed = strcmp(err.identifier,'oCC:Options');
end
assert(failed);
disp('V9 cached template and prevalence checks passed.');
end
