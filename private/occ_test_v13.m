function occ_test_v13()
%OCC_TEST_V13 Verify support limits, rarity corrections and inference.
state=rng;
guard=onCleanup(@() rng(state));
rng(323,'twister');
o=struct('seed',7,'m',4,'enhance',true,'v4',true,'v5',true,'v6',true, ...
    'v7',true,'v8',true,'v9',true,'v10',true,'v11',true,'v12',true, ...
    'softParents',true,'v13',true);
n=860;
X=sparse(double(rand(n,132)<.21));
Y=full(X(:,1:15))';
Y(16,:)=1:n==1;
Y(17,:)=0;
Y(18,:)=1;
for ensemble=[false true]
    before=rng;
    m=oCC_train(X,Y,o,ensemble);
    assert(isequal(before,rng));
    check_model(m,X(1:33,:));
    assert(m.calibration.offset(17)==-1 && m.calibration.offset(18)==0);
    if ~ensemble, assert(numel(m.chains{1}.features{16})==24); end
end
% A low-cardinality training panel has both empty and positive rows.
T=zeros(48,n);
idx=1:round(.9*n);
T(sub2ind(size(T),1+mod(idx,48),idx))=1;
for ensemble=[false true]
    m=oCC_train(X,T,o,ensemble);
    check_model(m,X(1:41,:));
    c=m.calibration;
    if isfield(c,'textCalibration')
        assert(c.textGain>0 && c.bonus==0 && ~c.force);
        assert(all(abs(c.cutoffShift)<=.04+eps));
    end
end
% Frequency scaling must preserve the mean direct score and every zero.
a.W=full(rand(size(X,2),7)); a.W(a.W<.8)=0; a.bias=rand(7,1);
b=occ_text_v13(a,X,T');
assert(isequal(a.W==0,b.W==0));
assert(norm(mean(X*a.W,1)'+a.bias-mean(X*b.W,1)'-b.bias)<1e-10);
% Test the cutoff fallback and a genuine utility improvement.
Y=logical(T);
prior=mean(Y,2);
rule=struct('bonus',0,'threshold',.3,'exponent',0,'guardSelected',false);
r=occ_text_v13(rule,double(Y),Y,prior,false);
assert(isequal(r,rule));
r=occ_text_v13(rule,.2*double(Y),Y,prior,false);
assert(r.textGain>0 && r.threshold<=.2);
o.v12=false;
caught=false;
try
    oCC_train(X,T,o);
catch err
    caught=strcmp(err.identifier,'oCC:Options');
end
assert(caught);
fprintf('V13 sparse support, training-only calibration and packed scoring passed.\n');
end

function check_model(m,X)
[P,S,R]=oCC_predict(m,X);
assert(isequal(P,double(S>=0)) && all(isfinite(S(:))));
for i=1:numel(m.chains)
    q=m.chains{i};
    for j=q.order
        assert(all(ismember(find(q.W(:,j)),q.features{j})));
        assert(numel(q.features{j})<=q.featureBudget && numel(q.parents{j})<=q.parentBudget);
    end
end
for kind={'compact','fast'}
    [A,B,C]=oCC_predict(oCC_pack(m,kind{1}),full(X),11);
    assert(isequal(A,P) && norm(S-B,'fro')<1e-9 && norm(R-C,'fro')<1e-9);
end
end
