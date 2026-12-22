function occ_test_pack_v9()
%OCC_TEST_PACK_V9 Sparse linear deployment, dense fallback and kernels.
state = rng;
cleanup = onCleanup(@() rng(state));
rng(283,'twister');
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'softParents',true,'M',.35,'k',.4,'m',3,'seed',9);
B = sparse(double(rand(200,61)<.06));
B(:,end) = 0;
dense = randn(200,12);
Y = [full(B(:,1:3))>0 dense(:,1)>.2 false(200,1) true(200,1)]';
for ensemble=[false true]
    for kernel=[false true]
        X = B;
        if kernel, X = dense; end
        m = oCC_train(X,Y,o,ensemble);
        assert(~issparse(m.calibration.force));
        compact = oCC_pack(m,'compact');
        fast = oCC_pack(m,'fast');
        assert(isequaln(fast,oCC_pack(compact,'fast')));
        assert(isequaln(fast,oCC_pack(fast,'fast')));
        for i=1:numel(m.chains)
            q = fast.chains{i};
            u = m.chains{i};
            assert(isequal(q.parents,u.parents) && isequal(q.order,u.order));
            if kernel
                assert(isequaln(q,compact.chains{i}));
            else
                assert(~isfield(q,'W') && isequal(q.linearT,u.W'));
            end
        end
        T = X(1:23,:);
        T(1,:) = 0;
        T(2,end) = 1;
        assert(isequal(size(oCC_predict(fast,T([],:))),[size(Y,1),0]));
        inputs = {sparse(T),full(T),randn(9,size(X,2))};
        for j=1:numel(inputs)
            Z = inputs{j};
            [P,A] = oCC_predict(m,Z,8);
            [Q,C] = oCC_predict(fast,Z,8);
            check(P,A,Q,C);
            [Q,C] = oCC_predict(fast,Z,3,'sparse');
            assert(issparse(Q));
            check(P,A,full(Q),C);
            assert(isequal(P,oCC_predict(fast,Z,1)));
        end
    end
end
% Zero direct budget leaves parent-only nodes and fixed labels intact.
o.M = 0;
m = oCC_train(B,Y,o);
fast = oCC_pack(m,'fast');
[P,A] = oCC_predict(m,B);
[Q,C] = oCC_predict(fast,B);
check(P,A,Q,C);
o.v9 = false;
o.M = .35;
m = oCC_train(B,Y,o);
m.options = rmfield(m.options,'v9');
fast = oCC_pack(m,'fast');
[P,A] = oCC_predict(m,B);
[Q,C] = oCC_predict(fast,B);
check(P,A,Q,C);
o.v8 = false;
m = oCC_train(B,Y,o);
failed = false;
try
    oCC_pack(m,'fast');
catch err
    failed = strcmp(err.identifier,'oCC:Pack');
end
assert(failed);
disp('V9 sparse deployment and dense fallback checks passed.');
end

function check(P,A,Q,C)
assert(isequal(P,Q) && isequal(Q,double(C>=0)));
assert(max(abs(A(:)-C(:)))<=1e-12*max(1,max(abs(A(:)))));
end
