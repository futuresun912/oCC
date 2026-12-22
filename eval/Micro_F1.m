function MicroF1 = Micro_F1(test_targets,predict_targets)
%MICRO_F1 Pooled F1, returning zero when neither matrix has any positives.
metrics = Evaluation(predict_targets,test_targets);
MicroF1 = metrics(4);
end
