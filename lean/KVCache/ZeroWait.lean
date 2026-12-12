import KVCache.TimelineBridge

/-! Zero-wait feasibility in the fixed-order prefix model and the
order-independence step of Corollary 1. -/

namespace KVCache.Snapshot

theorem prefixWait_nonneg (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) {i : ℕ} (hi : i ≤ s.count) : 0 ≤ s.prefixWait a i := by
  induction i with
  | zero => exact le_rfl
  | succ i ih =>
    have hp := ih (by omega)
    have ht := ha.tool_ready i (by omega)
    simp only [prefixWait]
    linarith

/-- Each term in the waiting objective is nonnegative. -/
theorem prefixWait_zero_iff (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) {i : ℕ} (hi : i ≤ s.count) :
    s.prefixWait a i = 0 ↔ ∀ j < i, a (j + 1) = (s.job j).ready := by
  induction i with
  | zero => simp [prefixWait]
  | succ i ih =>
    have hi' : i ≤ s.count := by omega
    have hNonneg := s.prefixWait_nonneg ha hi'
    have hReady := ha.tool_ready i (by omega)
    rw [prefixWait]
    constructor
    · intro h j hj
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hj) with rfl | hj'
      · linarith
      · exact (ih hi').1 (by linarith) j hj'
    · intro h
      have hp := (ih hi').2 (fun j hj => h j (by omega))
      rw [hp, h i (by omega)]
      simp

/-- The fixed order admits zero waiting exactly when its optimistic vector
meets all tool-return times and can be attained at a common retained total. -/
theorem zeroWait_iff (s : Snapshot) :
    (∃ K a, s.PrefixFeasible K a ∧ s.prefixWait a s.count = 0) ↔
      s.lower s.optimisticTime s.count ≤ s.upper s.optimisticTime s.count ∧
        ∀ i < s.count, s.optimisticTime (i + 1) = (s.job i).ready := by
  let b := s.optimisticTime
  let L := s.lower b s.count
  let U := s.upper b s.count
  have hb := s.optimisticTime_profile
  change (∃ K a, s.PrefixFeasible K a ∧ s.prefixWait a s.count = 0) ↔
    L ≤ U ∧ ∀ i < s.count, b (i + 1) = (s.job i).ready
  constructor
  · rintro ⟨K, a, ha, hZero⟩
    have hReady := (s.prefixWait_zero_iff ha le_rfl).1 hZero
    have hBReady (i : ℕ) (hi : i < s.count) : b (i + 1) = (s.job i).ready :=
      le_antisymm
        (hReady i hi ▸ s.optimisticTime_le_of_prefixFeasible ha (i + 1) (by omega))
        (hb.ready i hi)
    have hEq {i : ℕ} (hi : i < s.count) : b (i + 1) = a (i + 1) :=
      (hBReady i hi).trans (hReady i hi).symm
    have hReleases (i : ℕ) (hi : i ≤ s.count) : s.releases b i = s.releases a i := by
      induction i with
      | zero => rfl
      | succ i ih => simp only [releases, ih (by omega), hEq (by omega : i < s.count)]
    have hFeasB : s.PrefixFeasible K b :=
      ⟨ha.retained_le, hb.zero, hb.mono, hb.ready,
        fun i hi => hEq hi ▸ ha.bandwidth i hi,
        fun i hi => by
          rw [hReleases i (by omega), hEq hi]
          exact ha.capacity i hi⟩
    obtain ⟨hL, hU⟩ := (s.prefixFeasible_optimistic_iff K).1 hFeasB
    exact ⟨hL.trans hU, hBReady⟩
  · rintro ⟨hLE, hReady⟩
    have hFeasB := (s.prefixFeasible_optimistic_iff U).2 ⟨hLE, le_rfl⟩
    exact ⟨U, b, hFeasB, (s.prefixWait_zero_iff hFeasB le_rfl).2 hReady⟩

/-- The same zero-wait criterion for per-page read schedules. -/
theorem zeroWait_physical_iff (s : Snapshot) :
    (∃ K a timeline keep slotOf, s.PhysicalPlan K a timeline keep slotOf ∧
      s.prefixWait a s.count = 0) ↔
      s.lower s.optimisticTime s.count ≤ s.upper s.optimisticTime s.count ∧
        ∀ i < s.count, s.optimisticTime (i + 1) = (s.job i).ready := by
  rw [← s.zeroWait_iff]
  constructor
  · rintro ⟨K, a, _, _, _, hPlan, hZero⟩
    exact ⟨K, a, prefixFeasible_of_physicalPlan hPlan, hZero⟩
  · rintro ⟨K, a, ha, hZero⟩
    exact ⟨K, a, _, _, _, prefixFeasible_cutoffTimeline_physical ha, hZero⟩

end KVCache.Snapshot

namespace KVCache

private theorem list_sum_nonneg_and_zero (xs : List ℝ) (h : ∀ x ∈ xs, 0 ≤ x) :
    0 ≤ xs.sum ∧ (xs.sum = 0 ↔ ∀ x ∈ xs, x = 0) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hx := h x (by simp)
    obtain ⟨hn, hz⟩ := ih (fun t ht => h t (List.mem_cons_of_mem x ht))
    simp only [List.sum_cons, List.forall_mem_cons]
    exact ⟨by linarith, ⟨fun hsum => ⟨by linarith, hz.1 (by linarith)⟩,
      fun ⟨he, ht⟩ => by rw [he, hz.2 ht]; simp⟩⟩

/-- Zero total wait forces all recovery times to equal the corresponding return times. -/
theorem recover_eq_ready_of_zero {N : ℕ} (recover ready : Fin N → ℝ)
    (hReady : ∀ i, ready i ≤ recover i)
    (hZero : (List.ofFn (fun i => recover i - ready i)).sum = 0) : recover = ready := by
  have hNonneg : ∀ x ∈ List.ofFn (fun i => recover i - ready i), 0 ≤ x := by
    intro x hx
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
    exact sub_nonneg.mpr (hReady i)
  have hEach := (list_sum_nonneg_and_zero _ hNonneg).2.1 hZero
  funext i
  exact sub_eq_zero.mp (hEach _ (List.mem_ofFn.mpr ⟨i, rfl⟩))

/-- For any plan feasibility predicate independent of the enumerating order,
zero-wait feasibility is equivalent to zero-wait feasibility with recovery
times monotone in any chosen order of nondecreasing tool returns. An
enumeration may, in particular, be any permutation including ties. -/
theorem zeroWait_readyOrder_iff {N : ℕ} {Plan : Type} (feasible : Plan → Prop)
    (recover : Plan → Fin N → ℝ) (ready : Fin N → ℝ) (order : Fin N → Fin N)
    (hOrder : ∀ i j, i.val ≤ j.val → ready (order i) ≤ ready (order j)) :
    (∃ p, feasible p ∧ (∀ i, ready i ≤ recover p i) ∧
        (List.ofFn (fun i => recover p i - ready i)).sum = 0) ↔
      (∃ p, feasible p ∧ (∀ i, ready i ≤ recover p i) ∧
        (List.ofFn (fun i => recover p i - ready i)).sum = 0 ∧
        ∀ i j, i.val ≤ j.val → recover p (order i) ≤ recover p (order j)) := by
  constructor
  · rintro ⟨p, hp, hReady, hZero⟩
    have hEq := recover_eq_ready_of_zero (recover p) ready hReady hZero
    exact ⟨p, hp, hReady, hZero, hEq.symm ▸ hOrder⟩
  · rintro ⟨p, hp, hReady, hZero, _⟩
    exact ⟨p, hp, hReady, hZero⟩

end KVCache
