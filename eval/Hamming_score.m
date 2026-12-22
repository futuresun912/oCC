function HammingScore = Hamming_score(Pre_Labels,test_target)
%HAMMING_SCORE Fraction of correct decisions across all labels and examples.
metrics = Evaluation(Pre_Labels,test_target);
HammingScore = metrics(2);
end
