import KVCache

#print KVCache.Snapshot
#print KVCache.capacityFits
#print KVCache.Snapshot.PrefixFeasible
#print KVCache.Snapshot.ReservationFeasible
#print KVCache.Snapshot.PhysicalPlan

#check @KVCache.Retention.singleCutoff_reassign
#print axioms KVCache.Retention.singleCutoff_reassign

#check @KVCache.capacityFits_iff_capacityTime_le
#print axioms KVCache.capacityFits_iff_capacityTime_le
#check @KVCache.earliestReadPlan_meets_deadlines
#print axioms KVCache.earliestReadPlan_meets_deadlines
#check @KVCache.Snapshot.prefixFeasible_cutoffTimeline_assignment
#print axioms KVCache.Snapshot.prefixFeasible_cutoffTimeline_assignment
#check @KVCache.Snapshot.prefixFeasible_cutoffTimeline_physical
#print axioms KVCache.Snapshot.prefixFeasible_cutoffTimeline_physical
#check @KVCache.Snapshot.prefixFeasible_iff_physicalPlan
#print axioms KVCache.Snapshot.prefixFeasible_iff_physicalPlan

#check @KVCache.Snapshot.recoveryTime_le_of_prefixFeasible
#print axioms KVCache.Snapshot.recoveryTime_le_of_prefixFeasible
#check @KVCache.Snapshot.prefixFeasible_optimistic_iff
#print axioms KVCache.Snapshot.prefixFeasible_optimistic_iff

#check @KVCache.Snapshot.adjacent
#print axioms KVCache.Snapshot.adjacent
#check @KVCache.Snapshot.adjacent_aligned
#print axioms KVCache.Snapshot.adjacent_aligned

#check @KVCache.Snapshot.endpoint_attains_minimum
#print axioms KVCache.Snapshot.endpoint_attains_minimum
#check @KVCache.Snapshot.endpoint_attains_physical_minimum
#print axioms KVCache.Snapshot.endpoint_attains_physical_minimum

#check @KVCache.Snapshot.candidate_prefix_agrees
#print axioms KVCache.Snapshot.candidate_prefix_agrees
#check @KVCache.Snapshot.candidate_dominance
#print axioms KVCache.Snapshot.candidate_dominance

#check @KVCache.Snapshot.zeroWait_iff
#print axioms KVCache.Snapshot.zeroWait_iff
#check @KVCache.Snapshot.zeroWait_physical_iff
#print axioms KVCache.Snapshot.zeroWait_physical_iff
#check @KVCache.zeroWait_readyOrder_iff
#print axioms KVCache.zeroWait_readyOrder_iff
