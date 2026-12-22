function occ_test_v12()
%OCC_TEST_V12 Verify cached counts, subspace coverage and held-out cutoffs.
state=rng;
guard=onCleanup(@()rng(state));
rng(1281,'twister');
n=1200;
d=161;
X=sparse(double(rand(n,d)<.1));
Y=full([X(:,1:4) X(:,5)|X(:,6) (1:n)'==1 true(n,1) false(n,1)]);
H=occ_binary_cov_v9([X sparse(Y)],true);
assert(isequal(occ_mi(X,Y),occ_mi(X,Y,H(1:d,d+1:end))));
assert(isequal(occ_mi(Y,Y),occ_mi(Y,Y,H(d+1:end,d+1:end))));
o=struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'v10',true,'v11',true,'v12',true, ...
    'softParents',true,'seed',7,'m',4,'M',.8,'k',.25);
for ensemble=[false true]
    before=rng;
    m=oCC_train(X,Y',o,ensemble);
    assert(isequal(before,rng));
    assert(m.calibration.validationRows>=128);
    if ensemble
        for i=1:2:numel(m.chains)
            a=m.chains{i}.columns;
            b=m.chains{i+1}.columns;
            assert(numel(union(a,b))==d && numel(intersect(a,b))==1);
            assert(numel(a)==ceil(d/2) && numel(b)==ceil(d/2));
        end
    else
        % A single minority example activates the tighter support bound.
        assert(numel(m.chains{1}.features{6})==48);
    end
    for i=1:numel(m.chains)
        q=m.chains{i};
        for j=q.order
            other=setdiff(1:numel(q.columns),q.features{j});
            assert(nnz(q.W(other,j))==0);
            assert(numel(q.features{j})<=q.featureBudget);
            assert(numel(q.parents{j})<=q.parentBudget);
        end
        % Reconstruct the first node independently, ignoring columns
        % with zero coefficients in the length calculation.
        j=q.order(1);
        assert(isempty(q.parents{j}));
        f=find(q.W(:,j));
        B=full(X(1:31,q.columns(f)));
        r=q.meanLength(j);
        ref=(B*q.W(f,j)+q.bias(j)).*sqrt(1.5*r./(.5*r+sum(B.^2,2)));
        raw=occ_response(q,X(1:31,:),m.options.ridgeThreshold);
        assert(norm(ref-raw(j,:)')<1e-10);
    end
    T=X(1:35,:);
    [P,S,R]=oCC_predict(m,T);
    assert(all(P(end,:)==0) && all(P(end-1,:)==1));
    for kind={'compact','fast'}
        [A,B,C]=oCC_predict(oCC_pack(m,kind{1}),full(T),11);
        assert(isequal(P,A) && norm(B-S,'fro')<1e-10 && norm(C-R,'fro')<1e-10);
    end
end
% Turning calibration off leaves every training row available to fitting.
o.calibrate=false;
m=oCC_train(X,Y',o);
assert(m.calibration.validationRows==0 && ~isfield(m.calibration,'balanceAdjustment'));
o.v11=false;
caught=false;
try
    oCC_train(X,Y',o);
catch err
    caught=strcmp(err.identifier,'oCC:Options');
end
assert(caught);
check_balance();
end

function check_balance()
% Brute-force the single-label quality deltas, including exact matches
% and ties at the cutoff. Compare to the sparse interval implementation.
S=rand(7,170)*.7;
S(:,1)=.3;
Y=S>repmat([.12;.24;.3;.37;.51;0;1],1,170);
prior=mean(Y,2);
rule=struct('threshold',.3,'exponent',0,'cutoffShift',zeros(7,1));
got=occ_balance_v12(S,Y,prior,rule);
assert(isequal(rule,occ_balance_v12(S(:,1:127),Y(:,1:127),prior,rule)));
P=S>=.3;
P(6,:)=true;
P(7,:)=false;
expected=zeros(7,1);
for j=1:5
    best=0;
    for factor=[.85 1.2 .7 1.5 .5 2]
        Z=P;
        Z(j,:)=S(j,:)>=.3*factor;
        gain=quality(Z,Y)-quality(P,Y)-sqrt(nnz(Z~=P))-2*abs(log(factor));
        if gain>best
            expected(j)=(factor-1)*.3;
            best=gain;
        end
    end
end
assert(nnz(expected)>0 && norm(got.balanceAdjustment-expected)<1e-10);
end

function v=quality(P,Y)
tp=sum(P & Y,2);
den=sum(P,2)+sum(Y,2);
pos=nnz(Y);
v=-nnz(P~=Y)+min(4,1.5*pos/size(P,2))*nnz(all(P==Y,1))+ ...
    pos*(mean(2*tp./max(1,den))+2*sum(tp)/sum(den));
end
