function occ_test_v7()
%OCC_TEST_V7 Check equivalence of cached solves and contiguous prediction.
state=rng;
guard=onCleanup(@() rng(state));
rng(410,'twister');
n=128;
Y=double(mod((1:n)-1,6)==(0:5)');
O=struct('enhance',true,'v4',true,'v5',true,'v6',true,'m',3, ...
         'M',.36,'seed',17,'C',.79,'k',.3);
% Include a sparse margin fit, many unsupported columns, no nonzeros,
% correlated dense columns and the unchanged continuous kernel path.
cases={sparse([Y' double(rand(n,138)<.008)]), ...
    [sparse(Y') sparse(n,138)],sparse(n,144),double(rand(n,80)<.2),randn(n,8)};
for j=1:numel(cases)
    X=cases{j};
    T=X(1:33,:);
    % Unsupported features may be present at inference.
    if j==2 || j==3, T(:,end)=1; end
    for ensemble=[false true]
        opts=O;
        a=oCC_train(X,Y,opts,ensemble);
        opts.v7=true;
        before=rng;
        b=oCC_train(X,Y,opts,ensemble);
        assert(isequal(before,rng) && ~b.options.shared);
        [P,S]=oCC_predict(a,T);
        [Q,R]=oCC_predict(b,T,7);
        assert(isequal(P,Q) && max(abs(S(:)-R(:)))<1e-9);
        assert(isequal(P,full(oCC_predict(oCC_pack(b,'compact'),T,13,'sparse'))));
        for h=1:numel(a.chains)
            u=a.chains{h};
            v=b.chains{h};
            assert(isequal(u.order,v.order) && isequal(u.columns,v.columns));
            assert(isequal(u.features,v.features) && isequal(u.parents,v.parents));
            assert(max(abs(u.W(:)-v.W(:)))<1e-9);
            assert(max(abs(u.weight-v.weight))<1e-10);
            if isfield(v,'maskMarginAttempted')
                assert(u.maskMarginAttempted==v.maskMarginAttempted);
                assert(isequal(u.maskMarginUsed,v.maskMarginUsed));
            end
            if j<=3 && ~ensemble
                assert(v.maskMarginAttempted && all(v.maskMarginUsed));
                assert(~any(any(v.W(~any(X,1),:))));
            end
        end
    end
end
% Uncertainty propagation changes only decoding and its calibration.
for j=[1 5]
    opts=O;
    opts.v7=true;
    X=cases{j};
    T=X(1:30,:);
    for ens=[false true]
        opts.softParents=false;
        a=oCC_train(X,Y,opts,ens);
        opts.softParents=true;
        b=oCC_train(X,Y,opts,ens);
        [P,S]=oCC_predict(b,T,8);
        [Q,Z]=oCC_predict(oCC_pack(b,'compact'),T,4,'sparse');
        assert(isequal(P,full(Q)) && isequal(P,double(S>=0)));
        assert(max(abs(S(:)-Z(:)))<1e-9);
        for h=1:numel(a.chains)
            u=a.chains{h};
            v=b.chains{h};
            assert(v.softParents && isequal(u.W,v.W));
            assert(isequal(u.features,v.features) && isequal(u.parents,v.parents));
            assert(isequal(u.effects,v.effects) && isequal(u.order,v.order));
        end
    end
end
% Second node sees .2, .8, 0, 1 from its parent instead of 0, 1, 0, 1.
t=struct('columns',1,'center',[],'kernel',false,'v7',true,'W',[1 0], ...
    'bias',[0;0],'order',[1 2],'softParents',true);
t.parents={[],1};
t.effects={[],.75};
r=occ_response(t,[.2;.8;-2;2],.3);
assert(norm(r(2,:)-[.15 .6 0 .75])<1e-12);
t.softParents=false;
r=occ_response(t,[.2;.8;-2;2],.3);
assert(isequal(r(2,:),[0 .75 0 .75]));
% The cached binary Gram includes the bias and must not alter the gap.
X=cases{1}(:,1:64);
A=[X ones(n,1)];
for c=[.1 1 5]
    [w1,b1,i1]=occ_svm(X,Y(1,:)',c,40,1e-7);
    [w2,b2,i2]=occ_svm(X,Y(1,:)',c,40,1e-7,full(A'*A));
    assert(norm([w1-w2;b1-b2])<1e-10 && i2.converged && i1.converged);
    assert(abs(i1.objective-i2.objective)<1e-10);
    assert(i2.gap<=1e-14*max(1,i2.objective));
end
% The optional speed path cannot silently enable shared predictors.
bad=false;
try
    oCC_train(X,Y,struct('v7',true));
catch err
    bad=strcmp(err.identifier,'oCC:Options');
end
assert(bad);
end
