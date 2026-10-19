"""API-only bridge: upstream passes nsamples to an unsupported __call__ API.

Forward exactly the same budget and regularization to SHAP's public shap_values
method, then wrap its result in Explanation. No scoring/ranking change.
"""
def install():
    import inspect
    import numpy as np
    import shap
    original = shap.explainers.KernelExplainer
    if "nsamples" in inspect.signature(original.__call__).parameters:
        return
    if getattr(original, "_native_nsamples_bridge", False):
        return

    class KernelExplainerWithSampleBudget(original):
        _native_nsamples_bridge = True

        def __call__(self, X, l1_reg="num_features(10)", silent=False, nsamples="auto"):
            values = self.shap_values(X, l1_reg=l1_reg, silent=silent, nsamples=nsamples)
            if isinstance(values, list):
                values = np.stack(values, axis=-1)
            base = (np.tile(self.expected_value, (values.shape[0], 1))
                    if hasattr(self.expected_value, "__len__")
                    else np.tile(self.expected_value, values.shape[0]))
            return shap.Explanation(values, base_values=base, data=X,
                                    feature_names=getattr(self, "data_feature_names", None))

    shap.explainers.KernelExplainer = KernelExplainerWithSampleBudget
