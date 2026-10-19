Job 26007 stopped in preparation before writing the selection JSON or any new
deletion outcome. The safe panel was built from NumPy root-ID arrays, so its
members were NumPy int32 values that json.dumps cannot serialize. The fix casts
those panel event IDs to Python int. No intervention, matching rule, permutation,
eligibility rule, numerical bound or effect threshold was changed. Original
source archive and failure logs are retained here. Replacement job: 26008.
