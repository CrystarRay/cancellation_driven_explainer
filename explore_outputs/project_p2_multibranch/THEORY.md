# Exchange model and limitations

At incumbent retained world zᵦ(S), exchanging i for j changes two raw coordinates by a vector dᵦ with entries −(xᵢ−bᵢ) and +(xⱼ−bⱼ). The predicted residual is y−f(zᵦ(S)) + cᵦᵢ − cᵦⱼ. Replacing the intercept with the exact native logit cancels accumulated surrogate offset. With a derivative from point z₀ and an L-Lipschitz gradient along this segment, the absolute one-exchange error is bounded by

‖∇f(zᵦ(S))−∇f(z₀)‖ · ‖dᵦ‖ + L‖dᵦ‖²/2.

Refreshing the derivative at the incumbent removes the first term under the smoothness assumption. A large discrepancy between measured and linearly predicted incumbent residual is an observable warning. It neither proves gradient drift nor bounds the error in unseen donor worlds. Kinks in the attention/readout computation can invalidate a single smooth bound. Native verification ensures the best *measured average in-panel* loss does not deteriorate as probes are added. Worst-panel error, suppression and future-donor outcomes have no monotonicity guarantee.

For n eligible addresses, R=3 sampled reference worlds, cardinality k and T≤2 refinement rounds, dense screening costs O(TRk(n−k)) arithmetic and O(Rk(n−k)) temporary storage, plus bounded surrogate initialization (up to 12 descent swaps). Model cost depends on the native affected computation cone. At most six hard masks are tested, with one initial differentiated world and up to two additional batches of three differentiated worlds. Maximum selection cost is 28 logical worlds. Verification requires 22 more logical worlds when eight unseen replacements are requested. Prefix caching and packed replay reduce actual runtime. Each returned signed credit retains its factual-gradient meaning even when refreshed slopes were used in the search.
