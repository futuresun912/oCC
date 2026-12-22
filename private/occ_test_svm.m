function occ_test_svm()
%OCC_TEST_SVM Check both Newton paths and the optimality certificate.
% Penalizing the unit bias gives this closed form with no data columns.
[w,b,info] = occ_svm(zeros(3,0),[0;0;1],1,40,1e-9);
assert(isempty(w) && abs(b+2/7)<1e-12 && info.converged);
% Symmetric two-point fit has zero bias and w = 4*C/(1+4*C).
[w,b,info] = occ_svm([-1;1],[0;1],.75,40,1e-9);
assert(abs(w-.75)<1e-12 && abs(b)<1e-12 && info.converged);

% Enumerate all active sets independently of the solver. There is only
% one minimizer because the penalty is strictly convex in every weight.
X = [-4 0; -1 1; -.1 2; .1 .3; 2 -1; 4 1];
y = [0;0;1;0;1;1];
C = 1.3;
for design = {X,sparse([X X.^2 X.^3 X])}
    A = [full(design{1}) ones(size(y))];
    t = 2*y-1;
    reference = [];
    for mask=0:2^numel(t)-1
        I = bitget(mask,1:numel(t))' ~= 0;
        G = A(I,:);
        u = (eye(size(A,2))+2*C*(G'*G))\(2*C*G'*t(I));
        if isequal(t.*(A*u)<1,I)
            reference = u;
            break
        end
    end
    assert(~isempty(reference));
    [w,b,info] = occ_svm(design{1},y,C,40,1e-9);
    assert(info.converged && norm([w;b]-reference)<1e-8);
    loss = max(0,1-t.*(A*[w;b]));
    f = .5*(w'*w+b^2)+C*sum(loss.^2);
    assert(abs(f-info.objective)<1e-11 && info.gap<=1e-18*max(1,f));
end
% Nearly singular large columns can lose the ridge term in floating point.
X = 1e8*[-1 -1; -3 -3; 1 1; 3 3];
y = [0;0;1;1];
[w,b,info] = occ_svm(X,y,1,40,1e-5);
assert(all(isfinite([w;b;info.objective])) && all((X*w+b>=0)==y));

% The sparse matrix-free solve has a simple solution on orthogonal rows.
n = 320;
y = mod((1:n)',2);
[w,b,info] = occ_svm(speye(n),y,1,40,1e-9);
assert(info.converged && abs(b)<1e-10 && norm(w-(2*y-1)*2/3)<1e-9);
end
