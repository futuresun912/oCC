function occ_test_v8()
%OCC_TEST_V8 Check guarded set calibration, node structure and decoding.
state = rng;
guard = onCleanup(@() rng(state));
rng(714,'twister');

% A frequent two-label template can repair a low-confidence omission.
r = struct('bonus',0,'threshold',.3,'exponent',0);
s = repmat([.9;.299;0],1,64);
Y = repmat([true;true;false],1,64);
prior = [.9;.8;0];
fit = [ones(38,2) zeros(38,1); 1 0 0;0 0 0];
a = occ_template_guard(s,Y,prior,false,r,fit);
assert(a.guardSelected && a.bonus>0 && a.guardDelta(1)==1);
c = occ_rule(a,prior,false,0);
c.offset(prior==0) = -1;
[c.sets,c.support] = occ_templates(fit);
assert(isequal(occ_output(s,c)>=0,Y));

% Template counts may only come from fitY. There is no proposal if
% the scored rows contain a repeated set but fitY does not.
b = occ_template_guard(s,Y,prior,false,r,unique(fit,'rows'));
assert(~b.guardSelected && b.bonus==r.bonus);
b = occ_template_guard(s(:,1:29),Y(:,1:29),prior,false,r,fit);
assert(~b.guardSelected);
b = occ_template_guard(s,Y,zeros(3,1),false,r,fit);
assert(~b.guardSelected);
% Raising exact match by deleting every true positive of the second
% label violates the Macro-F1 guard, even with improved Hamming score.
Y(2,2:end) = false;
s(2,:) = .301;
fit = [ones(38,1) zeros(38,2); 1 1 0; 0 0 0];
b = occ_template_guard(s,Y,[.9;.025;0],false,r,fit);
assert(~b.guardSelected && b.bonus==0);

% Large and small kernels, including a partially populated final tile.
for rows=[37 573]
    X = randn(rows,11);
    Z = randn(256,11);
    D = occ_kernel(X,Z);
    assert(norm(D-occ_kernel(X,Z,true),'fro')<1e-11*max(1,norm(D,'fro')));
end
n = 300;
T = randn(n,20);
Y = [T(:,1:3)>0 T(:,1)>0.3 T(:,2)<-.4 true(n,1) false(n,1)]';
O = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
           'softParents',true,'m',4,'M',.35,'k',.4,'seed',49);
for binary=[false true]
    X = T;
    if binary, X = sparse(double(T>.1)); end
    for ensemble=[false true]
        O.v8 = false;
        old = oCC_train(X,Y,O,ensemble);
        O.v8 = true;
        before = rng;
        m = oCC_train(X,Y,O,ensemble);
        assert(isequal(before,rng) && ~m.options.shared);
        for j=1:numel(m.chains)
            u = m.chains{j};
            v = old.chains{j};
            assert(u.v8 && u.softParents && isequal(u.columns,v.columns));
            assert(isequal(u.parents,v.parents) && isequal(u.features,v.features));
            assert(isequal(u.order,v.order) && isequal(u.weight,v.weight));
            if binary, assert(isequal(u.W,v.W)); end
        end
        c = m.calibration;
        if c.guardSelected
            assert(c.guardDelta(1)>0 && c.guardDelta(2)>=-.003);
            assert(min(c.guardDelta(3:4))>=-.0025);
            [sets,freq] = occ_templates(double(Y'));
            assert(isequal(c.sets,sets) && isequal(c.support,freq));
        end
        B = X(1:43,:);
        [p,f] = oCC_predict(m,B,21);
        [q,g] = oCC_predict(oCC_pack(m,'compact'),B,8,'sparse');
        assert(isequal(p,full(q)) && max(abs(f(:)-g(:)))<1e-9);
        assert(isequal(p,double(f>=0)) && all(p(6,:)) && ~any(p(7,:)));
    end
end
O.per_N = 1;
m = oCC_train(X,Y,O,true);
assert(m.calibration.validationRows==0 && m.calibration.bonus==0);
failed = false;
try
    O.softParents=false;
    oCC_train(X,Y,O);
catch err
    failed = strcmp(err.identifier,'oCC:Options');
end
assert(failed);
disp('V8 guarded calibration, kernel and node checks passed.');
end
