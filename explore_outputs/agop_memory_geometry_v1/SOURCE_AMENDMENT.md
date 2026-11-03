# Serialization-only amendment before held-out evaluation

The first fit attempt completed node 8802's gradient and basis calculations,
then failed writing its audit because a NumPy boolean is not JSON serializable.
The incomplete audit, complete unused cache, log, original source and source
lock are retained in failed_serialization_attempt/. No held-out gradients had
been computed and no geometry metric was inspected.

The sole computational-source edit is conversion of the mean-direction
degeneracy flag to Python bool. Geometry, random seeds, qualification and
selection are identical. Restart all fitting calculations and save a v2 source
lock before execution; subsequent test checks the completed FIT_LOCK.json.
SOURCE_LOCK.json remains the original historical lock. SOURCE_LOCK_v2.json is
the active execution lock and names the previous lock and this amendment.
