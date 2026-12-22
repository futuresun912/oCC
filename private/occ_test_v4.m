function occ_test_v4()
% Compare cumulative calibration to explicit predictions on every rule.
before = rng;
guard = onCleanup(@() rng(before));
rng(482,'twister');
for mode=1:3
    n = 37;
    L = 13;
    Y = rand(L,n)<.14;
    prior = .01+.3*rand(L,1);
    S = randn(L,n)*.15+.42*Y;
    A = randn(L,n)*.18+.35*Y;
    B = randn(L,n)*.16+.34*Y;
    force = mode<3;
    ensemble = mode==2;
    c = struct('bonus',0,'threshold',.3,'exponent',0,'validationRows',n);
    q = occ_v4_rule(S,Y,prior,force,c,{A,B},ensemble);
    best = -Inf;
    grid = [0 0; .7 0; .55 1; .8 .75];
    for g=1:4
        w = grid(g,1);
        h = grid(g,2);
        R = (1-w)*S+w*(A+h*(B-A));
        for e=[0 .18 .32 .45 .55]
            for t=[.09 .12 .15 .17 .19 .21 .23 .25 .27 .30 .33 .36 .40 .45 .5]
                for top=double(force):-1:0
                    c.threshold=t;
                    c.exponent=e;
                    m=occ_rule(c,prior,logical(top),0);
                    pred=occ_output(R,m)>=0;
                    best=max(best,objective(pred,Y,ensemble));
                end
            end
        end
    end
    assert(abs(best-q.validationObjective)<1e-12);
    R = (1-q.mix)*S+q.mix*(A+q.local*(B-A));
    m = occ_rule(q,prior,~q.allowEmpty,0);
    assert(abs(best-objective(occ_output(R,m)>=0,Y,ensemble))<1e-12);
end
% Compact, sparse, continuous, constant, and mask-only modes.
o = struct('enhance',true,'v4',true,'seed',6,'m',3);
X = sparse(1:72,1+mod(1:72,12),1,72,110);
T = full(X(:,1:12))';
for en=[false true]
    m = oCC_train(X,T,o,en);
    assert(isfield(m,'margin') && m.calibration.marginConverged);
    [P,S] = oCC_predict(m,X);
    assert(isequal(P,T) && isequal(P,double(S>=0)));
    assert(isequal(P,oCC_predict(m,full(X),7)));
    a = o; a.M=.4;
    q = oCC_train(X,T,a,en);
    assert(~q.options.shared && ~isfield(q,'shared') && ~isfield(q,'margin'));
    a = o; a.shared=false;
    q = oCC_train(X,T,a,en);
    assert(~isfield(q,'shared') && ~isfield(q,'margin'));
    D = double(rand(72,30)<.13);
    U = [D(:,1:5) zeros(72,1) ones(72,1)]';
    q = oCC_train(D,U,o,en);
    [P,S] = oCC_predict(q,D);
    assert(isequal(P,double(S>=0)) && isequal(P,oCC_predict(q,D,3)));
    assert(all(P(6,:)==0) && all(P(7,:)==1));
    assert(isequal(size(oCC_predict(q,zeros(0,30))),[7,0]));
    for v=[0 1]
        t = v*ones(1,72);
        q = oCC_train(D,t,o,en);
        assert(isequal(oCC_predict(q,D),t));
    end
    q = oCC_train(randn(72,4),U,o,en);
    assert(~isfield(q,'shared') && ~isfield(q,'margin'));
end
z = occ_shared_fit(D,U');
[A,B] = occ_shared_predict(z,D);
[Ar,Br] = occ_shared_predict(z,sparse(D(1:5,:)));
assert(max(max(abs(A(:,1:5)-Ar)))<1e-10 && max(max(abs(B(:,1:5)-Br)))<1e-10);
end

function s=objective(P,Y,ensemble)
tp=sum(P & Y,2);
den=sum(P,2)+sum(Y,2);
exact=mean(all(P==Y,1));
macro=mean(2*tp./max(1,den));
micro=2*sum(tp)/max(1,sum(den));
risk=nnz(P~=Y)/max(1,nnz(Y));
if ensemble
    s=2*exact+1.5*macro+micro-1.15*risk-1.25*max(0,risk-1);
else
    s=2*exact+1.8*macro+micro-.35*risk-.75*max(0,risk-1.13);
end
end
