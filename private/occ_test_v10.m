function occ_test_v10()
%OCC_TEST_V10 Compare the tiled binary moments and both calibration paths.
state = rng;
cleanup = onCleanup(@() rng(state));
rng(1,'twister');
n = 157;
X = sparse(double(rand(n,289)<.055));
X(:,end) = 0;
A = [X sparse(n,650)];
% Test a final partial tile, compact support, empty support and both
% native fallbacks. Every binary covariance must agree exactly.
for block={X,A,sparse(n,378),sparse(double(rand(n,287)<.009)),full(X)}
    B = block{1};
    [H,mu] = occ_binary_cov_v9(B,true);
    [R,u] = occ_binary_cov_v9(B);
    assert(isequal(mu,u) && isequal(H,R) && issparse(H)==issparse(R));
    assert(isequal(full(H),full(B'*B)-n*(mu'*mu)));
end
Y = [full(X(:,1:6))>0 false(n,1) true(n,1)]';
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'softParents',true,'M',.13,'k',.4,'m',3,'seed',1);
for ensemble=[false true]
    o.v10 = false;
    a = oCC_train(X,Y,o,ensemble);
    o.v10 = true;
    b = oCC_train(X,Y,o,ensemble);
    check = b;
    check.options.v10 = false;
    for i=1:numel(b.chains)
        check.chains{i} = rmfield(b.chains{i},'v10');
    end
    % Includes feature and parent masks, coefficients, reliability,
    % thresholds and held-out or out-of-bag calibration diagnostics.
    assert(isequaln(check,a) && a.calibration.validationRows>0);
    packed = oCC_pack(b,'fast');
    Z = X(1:19,:);
    % Independently recover the score before output offsets/templates.
    reference = zeros(b.labels,size(Z,1));
    mass = zeros(b.labels,1);
    for i=1:numel(b.chains)
        q = b.chains{i};
        w = ones(b.labels,1);
        if ensemble, w = q.weight; end
        reference = reference+w.*occ_response(q,Z,b.options.ridgeThreshold);
        mass = mass+w;
    end
    reference = reference./mass;
    check_rank(b,Z,reference);
    check_rank(packed,Z,reference);
    changed = b;
    changed.calibration.offset(:) = -10;
    changed.calibration.force = false;
    changed.calibration.bonus = 0;
    check_rank(changed,Z,reference);
    opts = struct('solver','ridge','m',2,'calibrate',~ensemble);
    base = oCC_train(X(:,1:7),Y,opts,ensemble);
    [~,ordinary] = oCC_predict(base,Z(:,1:7));
    check_rank(base,Z(:,1:7),ordinary);
    check_rank(oCC_pack(base),Z(:,1:7),ordinary);
    for query={X(1:19,:),double(rand(11,size(X,2))<.45)}
        Z = query{1};
        [P,S] = oCC_predict(a,Z);
        for candidate={b,packed}
            [Q,T] = oCC_predict(candidate{1},Z);
            assert(isequal(P,Q) && max(abs(S(:)-T(:)))<1e-12);
        end
    end
end
% Wider training must screen before creating a feature Gram. Ensure
% a label's strongest signal survives even near the end of the vocabulary.
labels = double(rand(90,3)<.4);
wide = sparse(double(rand(90,1690)<.1));
wide(:,end-2:end) = labels;
keep = occ_screen_v10(wide,labels);
assert(numel(keep)==1536 && all(ismember(1688:1690,keep)) && issorted(keep));
assert(isequal(keep,occ_screen_v10(wide,labels)));
% Exercise the coordinate scatter with both regular and permuted columns.
X = sparse(90,8501);
X(:,1:100:end) = wide(:,end-85:end);
Y = labels';
o.M = .002;
o.per_F = 1;
o.m = 2;
for ensemble=[false true]
    b = oCC_train(X,Y,o,ensemble);
    for i=1:numel(b.chains)
        q = b.chains{i};
        assert(issparse(q.W) && size(q.W,1)==size(X,2));
        assert(q.featureBudget==17 && all(cellfun(@numel,q.features)<=17));
        assert(all(ismember(q.columns(q.screen),1:100:size(X,2))));
        for j=q.order
            assert(all(ismember(q.features{j},q.screen)));
            assert(all(ismember(find(q.W(:,j)),q.features{j})));
        end
    end
    Z = X(1:15,:);
    [P,S] = oCC_predict(b,Z);
    Z(:,2:100:end) = 1;
    [Q,T] = oCC_predict(oCC_pack(b,'fast'),Z,8);
    assert(isequal(P,Q) && max(abs(S(:)-T(:)))<1e-12);
end
o.v9 = false;
caught = false;
try
    oCC_train(X,Y,o);
catch err
    caught = strcmp(err.identifier,'oCC:Options');
end
assert(caught);
end

function check_rank(m,Z,reference)
[P,S] = oCC_predict(m,Z,7);
assert(isequal(P,oCC_predict(m,Z,7)));
for mode={'dense','sparse'}
    [Q,T,R] = oCC_predict(m,Z,7,mode{1});
    assert(issparse(Q)==strcmp(mode{1},'sparse') && ~issparse(T) && ~issparse(R));
    assert(isequal(P,full(Q)) && max(abs(S(:)-T(:)))<1e-12);
    assert(max(abs(R(:)-reference(:)))<1e-12);
    [Q,T,R] = oCC_predict(m,Z([],:),7,mode{1});
    assert(isequal(size(Q),[m.labels 0]) && isequal(size(Q),size(T),size(R)));
end
end
