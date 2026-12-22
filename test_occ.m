function test_occ()
%TEST_OCC Information calculations, optimizers, budget and prediction tests.
check_binary_metrics();
state = rng;
guard = onCleanup(@() rng(state));
occ_test_selection();
occ_test_svm();
occ_test_gram();
rng(18,'twister');
X = randn(48,16);
T = randn(17,16);
Y = [X(:,1:6)>0, X(:,1)>0, false(48,1), true(48,1)]';
for solver={'svm','ridge'}
    opts = struct('M',.5,'k',.3,'dim',2,'kmax',2,'seed',7,'solver',solver{1});
    old = rng;
    [p,s,m] = oCC(X,Y,T,opts);
    assert(isequal(old,rng) && isequal(size(p),[9 17]));
    assert(isequal(p,double(s>=0)) && all(isfinite(s(:))));
    assert(all(p(8,:)==0) && all(p(9,:)==1));
    assert(isequal(p,oCC_predict(m,sparse(T),1)) && isequal(p,oCC(X,Y,T,opts)));
    check_chain(m.chains{1},8,3);
    fast = oCC_pack(m);
    [P,S] = oCC_predict(oCC_pack(fast),T);
    assert(isequal(p,P) && norm(s-S,'fro')<1e-9);
    assert(~isfield(fast.chains{1},'weights') && isfield(m.chains{1},'weights'));
    opts.m = 4;
    opts.per_F = .25;
    opts.per_N = .75;
    opts.alg = 'random';
    [ep,ev,em] = EoCC(X,Y,T,opts);
    assert(isequal(old,rng) && isequal(ep,double(ev>=.5)));
    assert(isequal(ep,oCC_predict(em,T,5)));
    assert(all(ev(:)>=0 & ev(:)<=1));
    tally = zeros(size(ep));
    for j=1:4
        q = em.chains{j};
        assert(q.sampleCount==36 && numel(unique(q.columns))==4);
        check_chain(q,2,3);
        a = em;
        a.chains = {q};
        a.ensemble = false;
        tally = tally+oCC_predict(a,T);
    end
    assert(isequal(tally/4,ev));
    [packP,packS] = oCC_predict(oCC_pack(em),sparse(T),4);
    assert(isequal(ep,packP) && isequal(ev,packS));
end
% Post-chain calibration refits without validation rows and leaves the
% final full-data chain exactly unchanged.
cfg = struct('solver','ridge','M',.3,'calibrate',true);
[P,S,cm] = oCC(X,Y,T,cfg);
cfg.calibrate = false;
base = oCC_train(X,Y,cfg);
assert(isequal(cm.chains,base.chains) && cm.calibration.validationRows==10);
assert(isequal(P,double(S>=0)) && isequal(P,oCC_predict(cm,T,1)));
assert(isequal(P,oCC_predict(oCC_pack(cm),T,1)));
assert(all(P(8,:)==0) && all(P(9,:)==1));
bad(@() oCC_train(X,Y,struct('calibrate',true)));
bad(@() oCC_train(X,Y,struct('solver','ridge','calibrate',true),true));
% No labels can be proposed twice, even under completely tied information.
[only,~,a] = oCC(zeros(48,3),Y,ones(4,3),struct('k',0,'M',0));
assert(all(isfinite(only(:))));
check_chain(a.chains{1},0,0);
assert(isequal(oCC(1,1,1),1));
assert(isequal(oCC(X,zeros(2,48),T),zeros(2,17)));
assert(isequal(size(oCC_predict(m,zeros(0,16))),[9 0]));
% Check a chain node independently using ridge with a free bias.
[~,~,r] = oCC(X,Y,T,struct('solver','ridge','M',.5,'k',.3));
q = r.chains{1};
j = q.order(4);
F = [X(:,q.features{j}) double(Y(q.parents{j},:)')];
Z = F-mean(F,1);
v = (Z'*Z+eye(size(Z,2))) \ (Z'*double(Y(j,:)'));
assert(norm(v-[q.weights{j};q.effects{j}])<1e-10);
bad(@() oCC_train(X,Y'));
bad(@() oCC_train(X,Y,struct('M',1.1)));
bad(@() oCC_train(X,Y,struct('k',-1)));
bad(@() oCC_train(X,Y,struct('alg','none')));
bad(@() EoCC(X,Y,T,struct('per_F',0)));
bad(@() oCC_predict(m,T,0));
bad(@() oCC_predict(m,T(:,1:3)));
check_ranking();
check_enhanced();
occ_test_v4();
occ_test_v5();
occ_test_v6();
occ_test_v7();
occ_test_v8();
occ_test_v9();
occ_test_fast_v9();
occ_test_pack_v9();
occ_test_v10();
occ_test_v11();
occ_test_v12();
occ_test_v13();
bad(@() oCC_train(X,Y,struct('v5',true)));
fprintf('oCC and EoCC checks passed.\n');
end

function check_chain(q,M,k)
assert(isequal(sort(q.order),1:9));
for i=1:9
    j=q.order(i);
    f=q.features{j};
    a=q.parents{j};
    assert(numel(unique(f))==numel(f) && numel(f)<=M);
    assert(all(f>=1 & f<=numel(q.columns)));
    assert(numel(unique(a))==numel(a) && numel(a)<=k);
    assert(all(ismember(a,q.order(1:i-1))));
    assert(q.info{j}.converged);
end
end

function bad(f)
try
    f();
catch
    return
end
error('oCC:Test','Invalid input was accepted.');
end

function check_binary_metrics()
before = path;
guard = onCleanup(@() path(before));
addpath(fullfile(fileparts(mfilename('fullpath')),'eval'));
P = sparse([1 0; 0 0]);
Y = logical([1 1; 0 0]);
v = Evaluation(P,Y)';
assert(max(abs(v-[.5 .75 1/3 2/3]))<1e-12);
P = zeros(3,4);
Y = P;
v = Evaluation(P,Y)';
assert(isequal(v,[1 1 0 0]));
end

function check_ranking()
state = rng;
cleanup = onCleanup(@() rng(state));


B = dec2bin(0:7)-'0';
X = B(:,[1 1 2 3]);
Y = [B(:,1),max(B(:,1:2),[],2)]';
A = repmat(X,10,1);
T = repmat(Y,1,10);
opts = struct('M',.25,'k',.5,'solver','ridge');
a = oCC_train(A,T,opts);
opts.orderBoost = 0;
opts.conditionalWeight = 0;
b = oCC_train(A,T,opts);
assert(isequal(oCC_predict(a,X),oCC_predict(b,X)));
opts.orderBoost = 1;
opts.conditionalWeight = .65;
m = oCC_train(A,T,opts);
q = m.chains{1};
assert(isequal(q.order,[1 2]));
assert(isequal(q.parents{2},1) && isequal(q.features{2},3));
assert(isequal(oCC_predict(m,X),Y));
assert(isequal(oCC_predict(m,X,1),oCC_predict(m,X,8)));
[Z,R,e] = occ_assoc_v2(sparse(A),sparse(T'));
[U,H,h] = occ_assoc_v2(A,T');
assert(norm(Z-U,'fro')<1e-10 && norm(R-H,'fro')<1e-10 && norm(e-h)<1e-10);
opts.solver = 'svm';
opts.m = 2;
opts.alg = 'random';
opts.per_F = 1;
opts.per_N = 1;
[p,v] = EoCC(A,[T;ones(1,80);zeros(1,80)],X,opts);
assert(isequal(p,double(v>=.5)) && all(p(3,:)==1) && all(p(4,:)==0));

end

function check_enhanced()
rng(93,'twister');
X = randn(58,13);
Y = [X(:,1:5)>0,ones(58,1),zeros(58,1)]';
for binary=[false true]
    if binary, X = sparse(double(X>.2)); end
    for ensemble=[false true]
        opts = struct('enhance',true,'m',3,'seed',17,'k',.4,'M',.6);
        state = rng;
        m = oCC_train(X,Y,opts,ensemble);
        [P,S] = oCC_predict(m,X);
        assert(isequal(rng,state) && all(isfinite(S(:))) && isequal(P,double(S>=0)));
        assert(all(P(6,:)==1) && all(P(7,:)==0));
        assert(isequal(P,oCC_predict(m,X,3)));
        assert(m.calibration.validationRows>0);
        opts.calibrate = false;
        b = oCC_train(X,Y,opts,ensemble);
        assert(isequal(m.chains,b.chains) && b.calibration.validationRows==0);
        for i=1:numel(m.chains)
            q = m.chains{i};
            assert(isequal(sort(q.order),1:7));
            for h=1:numel(q.order)
                j = q.order(h);
                assert(all(ismember(q.parents{j},q.order(1:h-1))));
                f = q.features{j};
                assert(numel(f)<=q.featureBudget && numel(unique(f))==numel(f));
                if binary, assert(nnz(q.W(setdiff(1:size(q.W,1),f),j))==0); end
            end
        end
        if binary && ~ensemble
            % Cross-check a masked conditional fit against a direct primal solve.
            q = m.chains{1};
            j = q.order(4);
            f = q.features{j};
            A = [full(X(:,f)) double(Y(q.parents{j},:)')];
            Z = A-mean(A,1);
            lambda = max(.25,.14*sum(var(full(X),1,1)));
            D = diag([repmat(lambda,1,numel(f)), ...
                      repmat(3*max(1,lambda),1,numel(q.parents{j}))]);
            w = (Z'*Z+D)\(Z'*double(Y(j,:)'));
            assert(norm(w-[q.W(f,j);q.effects{j}])<1e-9);
        end
    end
end
o = struct('enhance',true);
assert(isequal(oCC(zeros(36,2),zeros(3,36),ones(4,2),o),zeros(3,4)));
assert(isequal(oCC(1,1,1,o),1));
assert(isequal(size(oCC_predict(m,zeros(0,13))),[7 0]));
bad(@() oCC_train(X,Y,struct('enhance',true,'solver','svm')));
bad(@() oCC_train(X,Y,struct('enhance',2)));
end
