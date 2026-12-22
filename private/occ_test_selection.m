function occ_test_selection()
%OCC_TEST_SELECTION Compare the count kernels with direct enumeration.
X = [1 0 0; 0 2 -1; 1 0 -1; 0 0 1; 0 2 1; 1 2 0; 0 0 1; 1 0 0];
X(:,2) = X(:,2)/2;
Y = [X(:,1:2) X(:,3)==1 X(:,1)==X(:,2) zeros(8,1) ones(8,1)];
for A={X,X(:,1),sparse(X),Y,sparse(Y)}
    Z = A{1};
    m = occ_mi(Z,Y);
    assert(isequal(occ_cmi(Z,Y(:,2)),occ_cmi(Z,Y(:,2),Z)));
    assert(isequal(size(m),[size(Z,2) size(Y,2)]));
    for j=1:size(Y,2)
        for i=1:size(Z,2)
            assert(abs(m(i,j)-direct(Y(:,j),full(Z(:,i)),zeros(8,1)))<1e-12);
        end
    end
    for B={X,X(:,1),sparse(Y)}
        S = B{1};
        c = occ_cmi(Z,Y(:,2),S);
        assert(isequal(size(c),[size(Z,2) size(S,2)]));
        for i=1:size(Z,2)
            for j=1:size(S,2)
                truth = direct(Y(:,2),full(S(:,j)),full(Z(:,i)));
                assert(abs(c(i,j)-truth)<1e-12);
            end
        end
    end
end

opts = struct('alg','cos','dim',2,'kmax',2,'M',2/3,'k',1/3);
[path,pa,f] = occ_structure(X,Y,opts);
assert(isequal(sort(path),1:6));
assert(isequal(path(end-1:end),5:6));
assert(all(cellfun(@isempty,[pa(5:6) f(5:6)])));
for i=1:4
    j = path(i);
    assert(numel(pa{j})==min(i-1,2) && all(ismember(pa{j},path(1:i-1))));
    assert(numel(unique(f{j}))==2 && all(ismember(f{j},1:3)));
end
opts.k = 0; opts.M = 0;
[order,pa,f] = occ_structure(zeros(8,2),repmat(Y(:,1),1,7),opts);
assert(isequal(sort(order),1:7) && all(cellfun(@isempty,[pa f])));
[order,pa,f] = occ_structure(X,Y(:,5:6),opts);
assert(isequal(order,1:2) && all(cellfun(@isempty,[pa f])));
opts.k = 1; opts.M = 1;
[order,pa,f] = occ_structure(X,Y(:,1),opts);
assert(isequal(order,1) && isempty(pa{1}) && isequal(f{1},1:3));
assert(isequal(occ_disc(X(:,1:2)),X(:,1:2)));

% The large-label shortcut must preserve prefix order on ties, and
% constant labels are excluded when counting the 64 active labels.
opts = struct('alg','random','M',.5,'k',3/64,'enhance',true);
W = repmat(Y(:,1),1,64);
[path,pa,f] = occ_structure(ones(8,6),[W zeros(8,1)],opts);
assert(path(end)==65 && isempty(pa{65}) && isempty(f{65}));
for i=1:64
    j = path(i);
    assert(isequal(f{j},1:3));
    assert(isequal(pa{j},path(1:min(3,i-1))));
end
end

function value = direct(t,s,x)
% Sum p(t,s,x)*log2(p(t,s|x)/(p(t|x)*p(s|x))) over observed cells.
value = 0;
for v=unique(x)'
    take = x==v;
    for a=unique(t)'
        for b=unique(s)'
            n = nnz(take & t==a & s==b);
            if n==0, continue; end
            value = value + n/numel(x)*log2(n*nnz(take)/ ...
                (nnz(take & t==a)*nnz(take & s==b)));
        end
    end
end
end
