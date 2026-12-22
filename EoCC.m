function [pred,votes,model] = EoCC(X,Y,Xt,opts)
%EOCC Ensemble of optimized classifier chains. Ties vote positive.
%   opts.per_F controls feature sampling, opts.per_N controls row sampling.
%   [pred,votes,model] = EoCC(X,Y,Xt,opts) also returns positive vote
%   fractions and a reusable ensemble for oCC_predict.
%   When enhance=true, the second output is a signed margin and the
%   boundary is zero for both single chains and ensembles.
if nargin<4, opts = struct(); end
model = oCC_train(X,Y,opts,true);
if nargout>1
    [pred,votes] = oCC_predict(model,Xt);
else
    pred = oCC_predict(model,Xt);
end
end
