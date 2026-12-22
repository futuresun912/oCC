function occ_test_v11()
%OCC_TEST_V11 Test the new fit using training data only.
state = rng;
guard = onCleanup(@()rng(state));
rng(927,'twister');
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'v10',true,'v11',true,'softParents',true, ...
    'M',.5,'k',.2,'m',4,'seed',7);
X = randn(1200,12);
Y = [abs(X(:,1))>1 rand(1200,32)<.125 false(1200,1) true(1200,1)]';
for ensemble=[false true]
    before = rng;
    m = oCC_train(X,Y,o,ensemble);
    assert(isequal(before,rng) && ~isfield(m.options,'subspaceEnsemble'));
    assert(isfield(m.calibration,'costAdjustment'));
    assert(all(m.calibration.costAdjustment(end-1:end)==0));
    for i=1:numel(m.chains)
        c=m.chains{i};
        assert(isfield(c,'slopeChange') && any(c.slopeChange(:)~=0));
        D=size(c.W,1);
        for j=1:size(Y,1)
            other=setdiff(1:D,c.features{j});
            assert(nnz(c.slopeChange(other,j))==0 && nnz(c.W(other,j))==0);
            assert(numel(c.features{j})<=c.featureBudget);
        end
        % A direct masked computation on the first non-constant node.
        j=c.order(1);
        f=c.features{j};
        assert(isempty(c.parents{j}));
        query=X(1:11,:);
        Z=(query(:,c.columns(f))-c.center(f))./c.scale(f);
        Z=max(-5,min(5,Z));
        reference=c.bias(j)+Z*c.W(f,j)+abs(Z)*c.slopeChange(f,j);
        S=occ_response(c,query,m.options.ridgeThreshold);
        assert(norm(reference-S(j,:)')<1e-11);
    end
    compare_pack(m,X(1:23,:));
    other=o;
    other.equalCost=true;
    ec=oCC_train(X,Y,other,ensemble);
    assert(isequal(ec.chains,m.chains));
    assert(all(ec.calibration.costAdjustment(end-1:end)==0));
    [~,~,r1]=oCC_predict(m,X(1:23,:));
    [~,~,r2]=oCC_predict(ec,X(1:23,:));
    assert(isequal(r1,r2));
    compare_pack(ec,X(1:23,:));
    if ~ensemble
        other=o;
        other.maskCosine=true;
        c=oCC_train(X,Y,other,ensemble);
        assert(isequal(c.chains,m.chains) && isequal(c.calibration,m.calibration));
    end
end
% For sufficiently wide sparse binary examples, the single-chain
% regularization must match an explicit change of C in the V10 solver.
n=93;
Y=double(mod((1:n)'-1,6)==(0:5));
X=sparse([Y double(rand(n,424)<.006)]);
o.calibrate=false;
o.M=.1;
a=oCC_train(X,Y',o,false);
v=o;
v.v11=false;
v.C=.25;
b=oCC_train(X,Y',v,false);
assert(isequal(a.chains{1}.W,b.chains{1}.W));
assert(isequal(a.chains{1}.features,b.chains{1}.features));
e=oCC_train(X,Y',o,true);
for i=1:numel(e.chains)
    c=e.chains{i};
    assert(c.maskMarginAttempted && all(c.maskMarginUsed));
    for j=1:6
        assert(~any(c.W(setdiff(1:size(c.W,1),c.features{j}),j)));
    end
end
compare_pack(a,X(1:21,:));
compare_pack(e,X(1:21,:));
test_cosine(o,X,Y);
test_cost(o,X,Y,a);
% Independent guard on the cost shift. Rare or constant labels are
% protected, while repeated errors in the operating region can move it.
r=struct('cutoffShift',zeros(4,1),'threshold',.3,'exponent',0);
S=repmat([.32;.26;.32;.32],1,200);
y=logical(repmat([0;1;0;1],1,200));
pri=[.2;.2;0;1];
q=occ_cutoffs_v11(S,y,pri,r);
assert(q.costAdjustment(1)>0 && q.costAdjustment(2)<0);
assert(all(q.costAdjustment(3:4)==0));
assert(isequal(r,occ_cutoffs_v11(S(:,1:127),y(:,1:127),pri,r)));
o.v10=false;
caught=false;
try
    oCC_train(X,Y',o);
catch err
    caught=strcmp(err.identifier,'oCC:Options');
end
assert(caught);
fprintf('V11 sparse weighting, masked slopes and cost calibration checks passed.\n');
end

function compare_pack(m,Z)
[P,S,R]=oCC_predict(m,Z);
for mode={'compact','fast'}
    [Q,T,U]=oCC_predict(oCC_pack(m,mode{1}),Z,5,'sparse');
    assert(isequal(full(Q),P) && isequal(P,double(S>=0)));
    assert(max(abs(T(:)-S(:)))<1e-11 && max(abs(U(:)-R(:)))<1e-11);
end
end

function test_cosine(o,X,Y)
% The cosine component is confined to the original mask. Verify the
% primal solution independently and check empty-query and packing paths.
v=o;
v.v11=false;
o.maskCosine=true;
for ensemble=[false true]
    m=oCC_train(X,Y',o,ensemble);
    plain=oCC_train(X,Y',v,ensemble);
    for i=1:numel(m.chains)
        c=m.chains{i};
        b=plain.chains{i};
        assert(isequal(c.features,b.features) && isequal(c.parents,b.parents));
        assert(isfield(c,'cosineMask') && nnz(c.cosineWeight)>0);
        for j=c.order
            outside=setdiff(1:size(c.W,1),c.features{j});
            assert(~nnz(c.cosineWeight(outside,j)) && ~nnz(c.cosineMask(outside,j)));
            assert(~nnz(c.W(outside,j)));
            assert(numel(c.effects{j})<=c.parentBudget);
            assert(norm(c.W(:,j)-.7*b.W(:,j))<1e-12);
        end
        if ~ensemble
            j=c.order(1);
            f=c.features{j};
            f=f(any(X(:,f),1));
            B=full(X(:,f));
            r=max(1,mean(sum(B.^2,2)));
            B=B.*sqrt(2*r./(r+sum(B.^2,2)));
            lambda=max(.25,.14*sum(var(full(X),1)));
            u=(B'*B+lambda*eye(numel(f)))\(B'*Y(:,j));
            assert(norm(c.cosineWeight(f,j)-.3*u)<1e-10);
            out=occ_response(c,X,m.options.ridgeThreshold);
            raw=occ_response(b,X,m.options.ridgeThreshold);
            assert(norm(out(j,:)'- .7*raw(j,:)'- .3*B*u)<1e-10);
        end
    end
    compare_pack(m,[X(1:21,:);sparse(1,size(X,2))]);
end
o.v11=false;
caught=false;
try
    oCC_train(X,Y',o);
catch err
    caught=strcmp(err.identifier,'oCC:Options');
end
assert(caught);
end

function test_cost(o,X,Y,plain)
% A bit just above and a bit just below the original cutoff. For 56
% positives and 72 negatives the 2:3 rule favors a positive prediction,
% while equal costs favor a negative one. Reassignment is worth more
% than the evidence penalty in either direction.
r=struct('cutoffShift',zeros(2,1),'threshold',.3,'exponent',0);
pri=[.4;.4];
S=repmat([.31;.29],1,128);
target=repmat((1:128)<=56,2,1);
old=occ_cutoffs_v11(S,target,pri,r);
assert(isequal(old,occ_cutoffs_v11(S,target,pri,r,false)));
ec=occ_cutoffs_v11(S,target,pri,r,true);
assert(isequal(old.costAdjustment,[0;-.025]));
assert(isequal(ec.costAdjustment,[.025;0]));
assert(isequal(r,occ_cutoffs_v11(S(:,1:127),target(:,1:127),pri,r,true)));
% Independently enumerate the penalized FP and FN objective on each
% label, including ties, nonzero prevalence shifts and boundary guards.
r.cutoffShift=[-.23;-.02;.06;.21];
pri=[.05;.2;.6;.8];
S=rand(4,224)*.65;
S(:,1)=r.threshold+r.cutoffShift;
target=rand(size(S))<.75*S;
for equal=[false true]
    got=occ_cutoffs_v11(S,target,pri,r,equal);
    fp=2+.5*equal;
    for j=1:numel(pri)
        base=r.threshold+r.cutoffShift(j);
        original=S(j,:)>=base;
        truth=target(j,:);
        best=Inf;
        for step=[0 .025 -.025 .05 -.05 .1 -.1 .15 -.15 .20]
            cut=base+step;
            if cut<.05 || cut>.55, continue; end
            P=S(j,:)>=cut;
            value=fp*nnz(P&~truth)+(5-fp)*nnz(~P&truth) ...
                +sqrt(nnz(P~=original))+10*abs(step);
            if value<best
                choice=step;
                best=value;
            end
        end
        assert(got.costAdjustment(j)==choice);
    end
end
o.equalCost=true;
a=oCC_train(X,Y',o);
assert(isequal(plain.chains,a.chains) && isequal(plain.calibration,a.calibration));
o.v11=false;
caught=false;
try
    oCC_train(X,Y',o);
catch err
    caught=strcmp(err.identifier,'oCC:Options');
end
assert(caught);
end
