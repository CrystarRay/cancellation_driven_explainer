import numpy as np

from sampling_cliff.cancellation_condition import clustered_auc, fit_logistic, predict


def test_case_weighted_classifier_does_not_change_when_one_query_is_duplicated_internally():
    cases=[[{"controls":[0.,1.,2.,3.],"score":0.,"label":False},
            {"controls":[0.,1.,2.,3.],"score":1.,"label":True}],
           [{"controls":[1.,0.,2.,3.],"score":.8,"label":True},
            {"controls":[1.,0.,2.,3.],"score":.2,"label":False}]]
    a=fit_logistic(cases,True)
    b=fit_logistic([cases[0]*20,cases[1]],True)
    np.testing.assert_allclose(a["coefficients"],b["coefficients"],atol=1e-12,rtol=1e-12)
    assert a["coefficients"][-1]>0
    assert predict(a,[0.,1.,2.,3.],1.)>predict(a,[0.,1.,2.,3.],0.)
    baseline=fit_logistic(cases,False)
    assert a["development_case_weighted_brier"]<baseline["development_case_weighted_brier"]


def test_cluster_auc_handles_ties_and_resamples_whole_queries():
    cases=[[{"label":True,"score":1.},{"label":False,"score":0.}],
           [{"label":True,"score":0.},{"label":False,"score":1.}]]
    record=clustered_auc(cases,"score")
    assert record["auc"]==.5
    assert record["cluster_bootstrap_95_interval"]==[0.,1.]
    empty=clustered_auc([[{"label":False,"score":0.}]],"score")
    assert empty["auc"] is None
