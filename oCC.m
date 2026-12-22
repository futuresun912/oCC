function [pred,scores,model] = oCC(X,Y,Xt,opts)
%OCC Optimized classifier chain, with L-by-N binary label matrices.
%   [pred,scores,model] = oCC(X,Y,Xt,opts) learns from training rows only.
%   See oCC_train for ordering, parent, feature and classifier options.
if nargin<4, opts = struct(); end
model = oCC_train(X,Y,opts);
if nargout>1
    [pred,scores] = oCC_predict(model,Xt);
else
    pred = oCC_predict(model,Xt);
end
end
