function occ_test_gram()
% Cached and direct binary moments, conditional ranks and parent scores.
before=rng;
guard=onCleanup(@() rng(before));
rng(384,'twister');
for n=[93 256]
    X = sparse(double(rand(n,145)<.07));
    X(:,5) = X(:,1);
    X(:,9) = 0;
    Y = double(rand(n,18)<.11);
    Y(:,2) = 1;
    Y(:,4) = 0;
    Y(:,7) = Y(:,1);
    T = [X sparse(Y)];
    H = occ_chain_gram(T);
    assert(isequal(H,full(T'*T)));
    H = H-n*(full(mean(T,1))'*full(mean(T,1)));
    H = (H+H')/2;
    o = struct('M',.1,'k',.23,'alg','cos','dim',2,'kmax',0, ...
        'enhance',true,'v4',true,'orderBoost',.3,'conditionalWeight',.25);
    [c,a,f] = occ_structure(X,Y,o);
    [cc,aa,ff] = occ_structure(X,Y,o,H);
    assert(isequal(c,cc) && isequal(a,aa) && isequal(f,ff));
    q = struct('kernel',false,'center',[],'columns',1:size(X,2));
    q.order = c; q.parents = a;
    q.W = randn(size(X,2),size(Y,2)); q.bias = randn(size(Y,2),1);
    S = full(X*q.W)'+q.bias;
    for j=c
        p = a{j};
        q.effects{j} = randn(numel(p),1);
        if ~isempty(p)
            S(j,:) = S(j,:)+q.effects{j}'*double(S(p,:)>=.3);
        end
    end
    computed = occ_response(q,X,.3);
    assert(max(abs(computed(:)-S(:)))<1e-12);
end
end
