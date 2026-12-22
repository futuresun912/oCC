function MacroF1 = Macro_F1(test_targets,predict_targets)
%MACRO_F1 Mean per-label F1, counting labels without positives as zero.
metrics = Evaluation(predict_targets,test_targets);
MacroF1 = metrics(3);
end
