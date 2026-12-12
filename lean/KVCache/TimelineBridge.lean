import KVCache.Endpoints
import KVCache.SerialPlan

namespace KVCache.Snapshot

noncomputable section

private theorem releases_append (s : Snapshot) {a : ℕ → ℝ} (hm : Monotone a)
    {i j : ℕ} (hij : i ≤ j) :
    ∃ extra, s.releases a j = s.releases a i ++ extra ∧ ∀ x ∈ extra, a (i + 1) ≤ x := by
  induction j with
  | zero =>
    have hi : i = 0 := by omega
    subst i
    exact ⟨[], by simp, by simp⟩
  | succ j ih =>
    by_cases hi : i ≤ j
    · obtain ⟨extra, h, hlate⟩ := ih hi
      refine ⟨extra ++ List.replicate (s.job j).pages (a (j + 1) + (s.job j).hold),
        by simp only [releases, h, List.append_assoc], ?_⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hlate x hx
      · rw [(List.mem_replicate.mp hx).2]
        have hm' := hm (show i + 1 ≤ j + 1 by omega)
        linarith [(s.job j).hold_nonneg]
    · have heq : i = j + 1 := by omega
      subst i
      exact ⟨[], by simp, by simp⟩

private theorem retained_fits_memory {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) : K ≤ s.memory :=
  h.retained_le.trans s.initially_fits

/-- The single read plan for all requests, with releases supplied by their recovery times. -/
def cutoffTimeline (s : Snapshot) (K : ℕ) (a : ℕ → ℝ) : Retention.Timeline ℝ where
  readCount := s.cumulativeReads K s.count
  start := earliestReadStart s.memory K s.pageTime (s.releases a s.count)
  finish j := earliestReadStart s.memory K s.pageTime (s.releases a s.count) j + s.pageTime
  recover i := a (i + 1)
  release i := a (i + 1) + (s.job i).hold

/-- All feasible prefix deadlines are respected by one common serial read plan. -/
theorem prefixFeasible_cutoffTimeline_reads {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) (i : ℕ) (hi : i < s.count) :
    SerialReads s.memory K (s.cumulativeReads K (i + 1)) s.pageTime
      (s.releases a s.count) (a (i + 1)) (s.cutoffTimeline K a).start := by
  let q : Fin s.count → ℕ := fun j => s.cumulativeReads K (j + 1)
  let t : Fin s.count → ℝ := fun j => a (j + 1)
  have htime (j : Fin s.count) : 0 ≤ t j :=
    h.zero ▸ h.monotone (Nat.zero_le _)
  apply earliestReadPlan_meets_deadlines (retained_fits_memory h) s.pageTime_pos.le
    q t htime ?_ (⟨i, hi⟩ : Fin s.count)
  intro j
  apply (serialReads_exists_iff (retained_fits_memory h) s.pageTime_pos.le (htime j)).mpr
  refine ⟨h.bandwidth j j.isLt, ?_⟩
  obtain ⟨extra, hevents, _⟩ := s.releases_append h.monotone (Nat.le_of_lt j.isLt)
  rw [hevents, ← s.cumulativeReservations_eq]
  exact capacityFits_mono_events (h.capacity j j.isLt)

theorem prefixFeasible_cutoffTimeline_total {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) :
    SerialReads s.memory K (s.cutoffTimeline K a).readCount s.pageTime
      (s.releases a s.count) (a s.count) (s.cutoffTimeline K a).start := by
  change SerialReads s.memory K (s.cumulativeReads K s.count) s.pageTime
    (s.releases a s.count) (a s.count) (s.cutoffTimeline K a).start
  cases hcount : s.count with
  | zero =>
    have hreads : s.cumulativeReads K 0 = 0 := by simp [cumulativeReads, pages]
    rw [hreads]
    exact ⟨by omega, by omega, by omega, by omega⟩
  | succ i =>
    have hi : i < s.count := by omega
    simpa only [hcount] using prefixFeasible_cutoffTimeline_reads h i hi

private theorem missingPrefix_cutoff (s : Snapshot) (K i : ℕ) :
    Retention.missingPrefix (fun j => (s.job j).pages)
      (Retention.greedyKeep (fun j => (s.job j).resident) K) i =
      s.cumulativeReads K i := by
  simp [Retention.missingPrefix, Retention.prefixSum_greedyKeep, cumulativeReads, pages, warm]

private def releaseCount (s : Snapshot) (a : ℕ → ℝ) (n : ℕ) (now : ℝ) : ℕ :=
  (((List.range n).filter (fun j =>
    @decide _ (Classical.propDecidable (a (j + 1) + (s.job j).hold ≤ now)))).map
      (fun j => (s.job j).pages)).sum

private theorem releasedBy_eq_releaseCount (s : Snapshot) (a : ℕ → ℝ) (n : ℕ) (now : ℝ) :
    releasedBy (s.releases a n) now = releaseCount s a n now := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [releases, releasedBy_append, ih]
    unfold releaseCount
    rw [List.range_succ, List.filter_append, List.map_append, List.sum_append]
    by_cases h : a (n + 1) + (s.job n).hold ≤ now <;> simp [releasedBy, h]

private def readCountBy (q : ℕ) (start : ℕ → ℝ) (now : ℝ) : ℕ :=
  ((List.range q).filter (fun j => @decide _ (Classical.propDecidable (start j ≤ now)))).length

private theorem readCountBy_le {M K q : ℕ} {δ t : ℝ} {events : List ℝ}
    {start : ℕ → ℝ} (hread : SerialReads M K q δ events t start) (now : ℝ) :
    readCountBy q start now ≤ M - K + releasedBy events now := by
  let started := (List.range q).filter
    (fun j => @decide _ (Classical.propDecidable (start j ≤ now)))
  have hset : started ⊆ List.range (M - K + releasedBy events now) := by
    intro j hj
    have hj' := List.mem_filter.mp hj
    have hstarted : start j ≤ now := of_decide_eq_true hj'.2
    have hslot := hread.slots j (List.mem_range.mp hj'.1)
    have hreleased := releasedBy_mono_time hstarted events
    exact List.mem_range.mpr (by omega)
  have hnodup : started.Nodup := List.filter_sublist.nodup (List.nodup_range (n := q))
  simpa [readCountBy, started] using hnodup.length_le_of_subset hset

/--
The cutoff timeline is a physical assignment. Read intervals have the page
duration, meet every request's recovery deadline, and satisfy the all-time
slot budget including in-flight reads. The ordinal is the interval index.
-/
theorem prefixFeasible_cutoffTimeline_assignment {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) :
    Retention.FeasibleAssignment (s.cutoffTimeline K a)
      (fun i => (s.job i).pages) (Retention.greedyKeep (fun i => (s.job i).resident) K)
      s.count s.memory id := by
  have hkeep (i : ℕ) : Retention.greedyKeep (fun j => (s.job j).resident) K i ≤ (s.job i).pages :=
    (Retention.greedyKeep_le _ _ i).trans (s.job i).resident_le_pages
  refine ⟨(s.missingPrefix_cutoff K s.count).symm, fun _ hi => hi, fun _ _ _ _ heq => heq, ?_, ?_⟩
  · intro i hi page hk hn
    have hRank := (Retention.missingOrdinal_block (fun j _ => hkeep j) hk hn).2
    rw [s.missingPrefix_cutoff] at hRank
    exact (prefixFeasible_cutoffTimeline_reads h i hi).finish _ hRank
  · intro now
    have hret : Retention.prefixSum (Retention.greedyKeep (fun i => (s.job i).resident) K)
        s.count = K := by
      rw [Retention.prefixSum_greedyKeep]
      exact min_eq_left h.retained_le
    have hs := readCountBy_le (prefixFeasible_cutoffTimeline_total h) now
    have hmem := retained_fits_memory h
    have hcount := releasedBy_eq_releaseCount s a s.count now
    unfold Retention.occupancy
    rw [hret]
    change K + readCountBy (s.cutoffTimeline K a).readCount (s.cutoffTimeline K a).start now
      - releaseCount s a s.count now ≤ s.memory
    rw [← hcount]
    omega

/--
A physical plan for the prescribed fixed order. This allows any legal
retained allocation and bijective labelling of read intervals by missing
pages. The read intervals, recovery times, releases and all-time
occupancy obey the snapshot model.
-/
structure PhysicalPlan (s : Snapshot) (K : ℕ) (a : ℕ → ℝ)
    (timeline : Retention.Timeline ℝ) (keep slotOf : ℕ → ℕ) : Prop where
  keep_total : Retention.prefixSum keep s.count = K
  keep_legal : ∀ i < s.count, keep i ≤ (s.job i).resident
  zero : a 0 = 0
  monotone : Monotone a
  tool_ready : ∀ i < s.count, (s.job i).ready ≤ a (i + 1)
  recover : ∀ i, timeline.recover i = a (i + 1)
  release : ∀ i, timeline.release i = a (i + 1) + (s.job i).hold
  starts_nonneg : ∀ j < timeline.readCount, 0 ≤ timeline.start j
  duration : ∀ j < timeline.readCount, timeline.finish j = timeline.start j + s.pageTime
  serial : ∀ j, j + 1 < timeline.readCount → timeline.finish j ≤ timeline.start (j + 1)
  assigned : Retention.FeasibleAssignment timeline (fun i => (s.job i).pages) keep
    s.count s.memory slotOf

/-- Prefix feasibility realizes the physical model using the canonical retained allocation. -/
theorem prefixFeasible_cutoffTimeline_physical {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) :
    s.PhysicalPlan K a (s.cutoffTimeline K a)
      (Retention.greedyKeep (fun i => (s.job i).resident) K) id := by
  have hReads := prefixFeasible_cutoffTimeline_total h
  refine ⟨?_, fun i _ => Retention.greedyKeep_le _ _ i, h.zero, h.monotone, h.tool_ready,
    fun _ => rfl, fun _ => rfl, hReads.nonneg, fun _ _ => rfl, hReads.consecutive,
    prefixFeasible_cutoffTimeline_assignment h⟩
  rw [Retention.prefixSum_greedyKeep]
  exact min_eq_left h.retained_le

private theorem PhysicalPlan.retained_le_warm {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ} {keep slotOf : ℕ → ℕ}
    (h : s.PhysicalPlan K a timeline keep slotOf) : K ≤ s.warm s.count := by
  have htotal := Retention.prefixSum_le h.keep_legal
  rwa [h.keep_total] at htotal

private theorem PhysicalPlan.start_mono {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ} {keep slotOf : ℕ → ℕ}
    (h : s.PhysicalPlan K a timeline keep slotOf) {i j : ℕ}
    (hij : i ≤ j) (hj : j < timeline.readCount) :
    timeline.start i ≤ timeline.start j := by
  induction j with
  | zero => simp [show i = 0 by omega]
  | succ j ih =>
    by_cases heq : i = j + 1
    · subst i
      rfl
    · have hprev := ih (by omega) (by omega)
      have hgap := h.serial j hj
      rw [h.duration j (by omega)] at hgap
      linarith [s.pageTime_pos]

private theorem PhysicalPlan.reassign {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ} {keep slotOf : ℕ → ℕ}
    (h : s.PhysicalPlan K a timeline keep slotOf) :
    s.PhysicalPlan K a timeline (Retention.greedyKeep (fun i => (s.job i).resident) K) id := by
  let _ : Std.IsPreorder ℝ := ⟨le_refl, fun _ _ _ => le_trans⟩
  have horder i j (hij : i ≤ j) (hj : j < timeline.readCount) :
      timeline.finish i ≤ timeline.finish j := by
    rw [h.duration i (by omega), h.duration j hj]
    exact add_le_add (h.start_mono hij hj) le_rfl
  have hrecovery i j (hij : i ≤ j) (_ : j < s.count) : timeline.recover i ≤ timeline.recover j := by
    rw [h.recover i, h.recover j]
    exact h.monotone (by omega)
  have hCutoff := Retention.singleCutoff_reassign timeline _ _ keep s.count s.memory slotOf
    h.keep_legal (fun i _ => (s.job i).resident_le_pages) horder hrecovery h.assigned
  dsimp only at hCutoff
  rw [h.keep_total] at hCutoff
  exact ⟨hCutoff.2.1, hCutoff.1, h.zero, h.monotone, h.tool_ready, h.recover, h.release,
    h.starts_nonneg, h.duration, h.serial, hCutoff.2.2.1⟩

private theorem PhysicalPlan.slots_at_read {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ} {keep slotOf : ℕ → ℕ}
    (h : s.PhysicalPlan K a timeline keep slotOf) (j : ℕ) (hj : j < timeline.readCount) :
    j + 1 ≤ s.memory - K + releasedBy (s.releases a s.count) (timeline.start j) := by
  let started := (List.range timeline.readCount).filter
    (fun i => @decide _ (Classical.propDecidable (timeline.start i ≤ timeline.start j)))
  have hset : List.range (j + 1) ⊆ started := by
    intro i hi
    have hij : i ≤ j := by
      have := List.mem_range.mp hi
      omega
    exact List.mem_filter.mpr ⟨List.mem_range.mpr (by omega), by simp [h.start_mono hij hj]⟩
  have hStarted : j + 1 ≤ readCountBy timeline.readCount timeline.start (timeline.start j) := by
    simpa [readCountBy, started] using
      (List.nodup_range (n := j + 1)).length_le_of_subset hset
  have hOccupancy := h.assigned.capacity (timeline.start j)
  have hRelease : timeline.release = fun i => a (i + 1) + (s.job i).hold :=
    funext h.release
  rw [Retention.occupancy, h.keep_total, hRelease] at hOccupancy
  change K + readCountBy timeline.readCount timeline.start (timeline.start j) -
    releaseCount s a s.count (timeline.start j) ≤ s.memory at hOccupancy
  rw [← s.releasedBy_eq_releaseCount] at hOccupancy
  have hmem := h.retained_le_warm.trans s.initially_fits
  omega

private theorem cutoffPhysical_prefix_bounds {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ}
    (h : s.PhysicalPlan K a timeline (Retention.greedyKeep (fun i => (s.job i).resident) K) id)
    (i : ℕ) (hi : i < s.count) :
    (s.cumulativeReads K (i + 1) : ℝ) * s.pageTime ≤ a (i + 1) ∧
      capacityFits s.memory s.pageTime (s.releases a i)
        (s.cumulativeReservations K (i + 1)) (a (i + 1)) := by
  let keep := Retention.greedyKeep (fun j => (s.job j).resident) K
  let q := s.cumulativeReads K (i + 1)
  have hlegal j : keep j ≤ (s.job j).pages :=
    (Retention.greedyKeep_le _ _ j).trans (s.job j).resident_le_pages
  have hq : q = Retention.missingPrefix (fun j => (s.job j).pages) keep (i + 1) :=
    (s.missingPrefix_cutoff K (i + 1)).symm
  have hCount : q ≤ timeline.readCount := by
    rw [hq, h.assigned.readCount_eq]
    exact Retention.missingPrefix_mono (by omega) (fun j _ => hlegal j)
  have hserial : SerialReads s.memory K q s.pageTime (s.releases a s.count)
      (a (i + 1)) timeline.start := by
    refine ⟨fun j hj => h.starts_nonneg j (hj.trans_le hCount), ?_,
      fun j hj => h.slots_at_read j (hj.trans_le hCount), ?_⟩
    · intro rank hr
      have hr' := hr
      rw [hq] at hr'
      obtain ⟨j, hj, page, hKeep, hPage, hOrdinal⟩ :=
        Retention.missingOrdinal_exists (fun j _ => hlegal j) hr'
      have hDone := h.assigned.ready j (by omega) page hKeep hPage
      change timeline.finish (Retention.missingOrdinal (fun j => (s.job j).pages) keep j page)
        ≤ timeline.recover j at hDone
      rw [hOrdinal, h.duration rank (hr.trans_le hCount), h.recover j] at hDone
      exact hDone.trans (h.monotone (by omega))
    · intro j hj
      have hgap := h.serial j (hj.trans_le hCount)
      rw [h.duration j (by omega)] at hgap
      exact hgap
  have hmem := h.retained_le_warm.trans s.initially_fits
  have ht : 0 ≤ a (i + 1) := h.zero ▸ h.monotone (Nat.zero_le _)
  obtain ⟨hband, hcap⟩ := (serialReads_exists_iff hmem s.pageTime_pos.le ht).mp ⟨_, hserial⟩
  refine ⟨hband, ?_⟩
  obtain ⟨extra, hEvents, hLate⟩ := s.releases_append h.monotone (Nat.le_of_lt hi)
  rw [hEvents] at hcap
  rw [s.cumulativeReservations_eq]
  exact capacityFits_removeLate s.pageTime_pos hLate hcap

/-- Every physical plan satisfies the prefix inequalities after cutoff reallocation. -/
theorem prefixFeasible_of_physicalPlan {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    {timeline : Retention.Timeline ℝ} {keep slotOf : ℕ → ℕ}
    (h : s.PhysicalPlan K a timeline keep slotOf) : s.PrefixFeasible K a := by
  have hc := h.reassign
  exact ⟨h.retained_le_warm, h.zero, h.monotone, h.tool_ready,
    fun i hi => (cutoffPhysical_prefix_bounds hc i hi).1,
    fun i hi => (cutoffPhysical_prefix_bounds hc i hi).2⟩

/-- The prefix inequalities and the event-level model admit the same recovery vectors. -/
theorem prefixFeasible_iff_physicalPlan (s : Snapshot) (K : ℕ) (a : ℕ → ℝ) :
    s.PrefixFeasible K a ↔
      ∃ (timeline : Retention.Timeline ℝ) (keep slotOf : ℕ → ℕ),
        s.PhysicalPlan K a timeline keep slotOf := by
  exact ⟨fun h => ⟨_, _, _, prefixFeasible_cutoffTimeline_physical h⟩,
    fun ⟨_, _, _, h⟩ => prefixFeasible_of_physicalPlan h⟩

/-- An endpoint attains the minimum waiting time among all physical plans. -/
theorem endpoint_attains_physical_minimum (s : Snapshot) :
    let L := s.lower s.optimisticTime s.count
    let U := s.upper s.optimisticTime s.count
    ∃ E, (if L ≤ U then E = U else E = U ∨ E = L) ∧
      s.PhysicalPlan E (s.recoveryTime E) (s.cutoffTimeline E (s.recoveryTime E))
        (Retention.greedyKeep (fun i => (s.job i).resident) E) id ∧
      (U < L → s.ReservationFeasible L →
        s.prefixWait (s.recoveryTime L) s.count ≤ s.prefixWait (s.recoveryTime U) s.count →
        E = L) ∧
      ∀ K a timeline keep slotOf, s.PhysicalPlan K a timeline keep slotOf →
        s.prefixWait (s.recoveryTime E) s.count ≤ s.prefixWait a s.count := by
  obtain ⟨E, hEndpoint, hFeasible, hPreferL, hMinimum⟩ := s.endpoint_attains_minimum
  exact ⟨E, hEndpoint, prefixFeasible_cutoffTimeline_physical hFeasible, hPreferL,
    fun K a _ _ _ h => hMinimum K a (prefixFeasible_of_physicalPlan h)⟩

end

end KVCache.Snapshot
