function occ_test_v6()
% Check strict per-node supports independently of dense coefficient storage.
state = rng;
guard = onCleanup(@() rng(state));
rng(608,'twister');
n = 100;
Y = double(mod((1:n)'-1,5)==(0:4));
D = sparse([Y double(rand(n,115)<.009)]);
U = sparse(double(rand(n,70)<.17));
Y2 = double([U(:,1:4) U(:,5:8) true(n,1) false(n,1)]);
opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'M',.25,'k',.25, ...
    'm',4,'seed',12);
for mode=1:2
    if mode==1
        X = D;
        targets = Y';
    else
        X = U;
        targets = Y2';
    end
    for ensemble=[false true]
        before = rng;
        m = oCC_train(X,targets,opts,ensemble);
        assert(isequal(before,rng) && ~m.options.shared);
        assert(~isfield(m,'shared') && ~isfield(m,'margin'));
        [pred,scores] = oCC_predict(m,X,23);
        sumScore = zeros(size(targets));
        mass = zeros(m.labels,1);
        for i=1:numel(m.chains)
            q = m.chains{i};
            x = X(:,q.columns);
            a = zeros(size(targets));
            assert(all(isfinite(q.weight)) && all(q.weight>0));
            assert(q.ridgeRanking && ~q.kernel);
            if mode==1 && ~ensemble
                assert(q.maskMarginAttempted && all(q.maskMarginUsed));
            end
            for j=q.order
                f = q.features{j};
                p = q.parents{j};
                assert(numel(f)<=round(opts.M*size(x,2)));
                assert(nnz(q.W(setdiff(1:size(x,2),f),j))==0);
                a(j,:) = q.bias(j)+full(x(:,f)*q.W(f,j))';
                if ~isempty(p)
                    a(j,:) = a(j,:)+q.effects{j}'*double(a(p,:)>=m.options.ridgeThreshold);
                end
            end
            b = occ_response(q,X,m.options.ridgeThreshold);
            assert(max(abs(a(:)-b(:)))<1e-11);
            if ensemble
                mass = mass+q.weight;
                sumScore = sumScore+q.weight.*a;
            else
                mass = 1;
                sumScore = a;
            end
        end
        ref = occ_output(sumScore./mass,m.calibration);
        assert(max(abs(ref(:)-scores(:)))<1e-11);
        fast = opts;
        fast.nodeMargin = false;
        lite = oCC_train(X,targets,fast,ensemble);
        assert(~lite.options.shared && ~lite.calibration.nodeMarginGrid);
        for k=1:numel(m.chains)
            assert(~lite.chains{k}.maskMarginAttempted);
            assert(isequal(lite.chains{k}.features,m.chains{k}.features));
            assert(isequal(lite.chains{k}.parents,m.chains{k}.parents));
        end
        if mode==2, assert(isequal(pred,oCC_predict(lite,X))); end
        compact = oCC_pack(m,'compact');
        assert(isequal(pred,full(oCC_predict(compact,X,23,'sparse'))));
    end
end
% Narrow support, many labels, sparse and low-cardinality covariates.
V = sparse(1:n,1+mod((1:n)-1,97),1,n,180);
labels = double(rand(80,n)<.05);
m = oCC_train(V,labels,opts,true);
assert(m.calibration.adjustedOOB);
q = m.chains{1};
assert(~q.ridgeRanking && ~q.maskMarginAttempted);
assert(isequal(oCC_predict(m,V),oCC_predict(m,V,29)));
% Zero direct budget admits no direct feature dependencies.
o = opts; o.M=0;
m = oCC_train(U,Y2',o);
assert(isequal(oCC_predict(m,U),oCC_predict(m,full(1-U))));
% No shared prediction is possible in V6.
o = opts; o.shared=true;
failed = false;
try
    oCC_train(U,Y2',o);
catch err
    failed = strcmp(err.identifier,'oCC:Options');
end
assert(failed);
% The V6 branch is inactive for continuous predictors.
X = randn(n,6);
o = opts; o.shared=false;
p = oCC(X,Y',X,o);
o.v6 = false;
assert(isequal(p,oCC(X,Y',X,o)));
end
