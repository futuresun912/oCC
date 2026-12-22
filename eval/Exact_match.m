function ExactMatch = Exact_match(Pre_Labels,test_target)
%EXACT_MATCH Fraction of examples with every label correct.
metrics = Evaluation(Pre_Labels,test_target);
ExactMatch = metrics(1);
end
