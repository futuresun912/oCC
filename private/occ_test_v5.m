function occ_test_v5()
% A compact copy drops training metadata, never predictive information.
state = rng;
guard = onCleanup(@() rng(state));
rng(297,'twister');
X = randn(65,21);
Y = double([X(:,1:5)>0 ones(65,1) zeros(65,1)]');
opts = struct('enhance',true,'v4',true,'v5',true,'m',3);
for binary=[false true]
    if binary, X = sparse(double(X>1)); end
    for en=[false true]
        m = oCC_train(X,Y,opts,en);
        [P,S] = oCC_predict(m,X,9);
        a = oCC_pack(m,'compact');
        assert(isequaln(a,oCC_pack(a,'compact')));
        assert(isequaln(m,oCC_pack(m)));
        assert(isfield(m.chains{1},'info') && ~isfield(a.chains{1},'info'));
        assert(isfield(a.chains{1},'features')==a.chains{1}.kernel);
        [Q,R] = oCC_predict(a,X,9,'sparse');
        assert(issparse(Q) && isequal(P,full(Q)) && isequal(S,R));
        assert(isequal(P,oCC_predict(m,X,9)));
        assert(isequal(P,full(oCC_predict(a,X,7,'sparse'))));
        [Z,W] = oCC_predict(a,zeros(0,size(X,2)),7,'sparse');
        assert(issparse(Z) && isequal(size(Z),[7 0]) && isequal(size(Z),size(W)));
    end
end
% Check the selected point against the objective evaluated by direct
% predictions on a synthetic inner validation panel in both regimes.
for L=[80 240]
    n=145;
    prior=(2.4/L)*ones(L,1);
    T=rand(L,n)<prior;
    S=.15*randn(L,n)+.3*T;
    A=.06*randn(L,n)+.22*T;
    B=.08*randn(L,n)+.25*T;
    for en=[false true]
        c=struct('bonus',0,'threshold',.3,'exponent',0,'validationRows',n);
        q=occ_v4_rule(S,T,prior,false,c,{A,B},en,true);
        g=occ_v4_rule(S,T,prior,false,c,{A,B},en,true,true);
        assert(isequaln(q,g));
        alt=occ_v4_rule(S,T,prior,false,c,{A,B},en,true,false);
        if q.rare || ~en
            assert(isequaln(q,alt));
        else
            old=occ_v4_rule(S,T,prior,false,c,{A,B},en,false);
            assert(isequaln(old,rmfield(alt,{'wide','rare'})));
        end
        assert(q.wide && q.rare==(L==240));
        M=occ_rule(q,prior,false,0);
        P=occ_output((1-q.mix)*S+q.mix*(A+q.local*(B-A)),M)>=0;
        e=mean(all(P==T,1));
        den=sum(P,2)+sum(T,2);
        tp=sum(P&T,2);
        ma=mean(2*tp./max(1,den));
        mi=2*sum(tp)/max(1,sum(den));
        r=nnz(P~=T)/max(1,nnz(T));
        if q.rare
            v=2*e+4*ma+mi-.15*r-2.5*max(0,r-(1.23-.18*en));
        elseif en
            v=1.7*e+ma+mi-2.6*r;
        else
            v=2*e+1.8*ma+mi-.35*r-.75*max(0,r-1.13);
        end
        assert(abs(v-q.validationObjective)<1e-12);
    end
end
end
