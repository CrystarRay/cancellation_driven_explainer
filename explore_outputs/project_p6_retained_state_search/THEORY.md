# What the sparse surrogate estimates

Let x_b(S) denote the history with only S factual in the eligible pool. The initial linear model expands the native logit at x_b(∅). Its intercept is exact. With differentiable native replay, the linear error along a restoration path equals the integral of the change in directional derivative along that path. A smaller k can keep restoration closer to the expansion point even when the omitted complement is large. Feature values and model curvature determine this distance; cardinality alone is insufficient.

For proposed edit T at incumbent S, the search predicts r_b(T) = measured r_b(S) + Σ_i (1[i∈T]−1[i∈S])c[b,i]. The exact intercept corrects accumulated level error. Fixed c[b,i] does not correct every local slope or interaction. The search accepts only measured improvements and best-so-far panel loss cannot increase. There is no guarantee about the global optimum, causal attribution, held-out donors or suppression.

With B=3 references, neighbor count k(d−k) and a bounded pair shortlist M≤56, each search round scores O(Bk(d−k)) directional changes plus sorting and O(BM²) pair work. The initializer makes at most twelve similar surrogate passes. Native graph work depends on affected updates, attention reach and architecture, separately from d. Cached factual prefix states are common to all methods. [Native audit](NUMERICAL_VALIDATION.md)
