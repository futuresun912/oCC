function occ_test_fast_v9()
%OCC_TEST_FAST_V9 Compact covariance must not change chain structure.
state = rng;
guard = onCleanup(@() rng(state));
rng(91,'twister');
% Empty support, sparse support and the dense fallback.
A = sparse(83,300);
A(:,[3 37 121 299]) = [ones(83,1) double(rand(83,3)<.2)];
for block={sparse(83,300),A,sparse(double(rand(83,300)<.08))}
    B = block{1};
    [H,mu] = occ_binary_cov_v9(B);
    ref = full(B'*B)-size(B,1)*(mu'*mu);
    assert(isequal(full(H),ref) && isequal(mu,full(mean(B,1))));
    assert(issparse(H)==(3*nnz(mu)<=size(B,2)));
end

% Disable learned calibration to isolate the covariance path. Exercise
% both COS spaces, distinct feature budgets, masked pilot ranking and
% sparse node margins. An unseen column can be active at prediction.
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'softParents',true,'calibrate',false,'k',.4);
for n=[83 320]
    Y = double(mod(1:n,5)==(0:4)');
    X = sparse(n,270);
    X(:,1:30) = [Y' double(rand(n,25)<.03)];
    T = X(1:19,:);
    T(:,end) = 1;
    for fraction=[.04 .3]
        o.M = fraction;
        o.v9 = false;
        a = oCC_train(X,Y,o);
        o.v9 = true;
        b = oCC_train(X,Y,o);
        u = a.chains{1};
        v = b.chains{1};
        assert(isequal(u.order,v.order) && isequal(u.parents,v.parents));
        assert(isequal(u.features,v.features) && isequal(u.W,v.W));
        assert(isequal(u.bias,v.bias) && isequal(u.effects,v.effects));
        assert(isequal(u.weight,v.weight) && isequal(u.maskMarginUsed,v.maskMarginUsed));
        [P,S] = oCC_predict(a,T);
        [Q,R] = oCC_predict(b,T);
        assert(isequal(P,Q) && isequal(S,R));
    end
end
end
