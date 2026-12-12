import KVCache.Capacity

namespace KVCache

noncomputable section

/-- Earliest completion of the first q reads, if the required slots exist. -/
def earliestReadCompletion (M K : ℕ) (δ : ℝ) (events : List ℝ) (q : ℕ) : ℝ :=
  max ((q : ℝ) * δ) (capacityTime M δ events (K + q))

/-- Start of read j in the earliest serial plan, with j counted from zero. -/
def earliestReadStart (M K : ℕ) (δ : ℝ) (events : List ℝ) (j : ℕ) : ℝ :=
  earliestReadCompletion M K δ events (j + 1) - δ

theorem earliestReadCompletion_zero {M K : ℕ} {δ : ℝ} {events : List ℝ} (hK : K ≤ M) :
    earliestReadCompletion M K δ events 0 = 0 := by
  simp [earliestReadCompletion, capacityTime, Nat.sub_eq_zero_of_le hK]

private theorem feasibleReadStart_mono {M K q : ℕ} {δ t : ℝ} {events : List ℝ}
    {start : ℕ → ℝ} (hread : SerialReads M K q δ events t start) (hδ : 0 ≤ δ)
    {i j : ℕ} (hij : i ≤ j) (hj : j < q) :
    start i ≤ start j := by
  induction j with
  | zero => simp [show i = 0 by omega]
  | succ j ih =>
    by_cases heq : i = j + 1
    · subst i
      rfl
    · have hprev := ih (by omega) (by omega)
      have hgap := hread.consecutive j hj
      linarith

private theorem serialReads_truncate {M K q j : ℕ} {δ t : ℝ} {events : List ℝ}
    {start : ℕ → ℝ} (hread : SerialReads M K q δ events t start)
    (hδ : 0 ≤ δ) (hj : j < q) :
    SerialReads M K (j + 1) δ events (start j + δ) start := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k hk
    exact hread.nonneg k (by omega)
  · intro k hk
    exact add_le_add (feasibleReadStart_mono hread hδ (i := k) (by omega) hj) le_rfl
  · intro k hk
    exact hread.slots k (by omega)
  · intro k hk
    exact hread.consecutive k (by omega)

/-- Every feasible serial plan starts each read no earlier than this plan. -/
theorem earliestReadStart_le_of_feasible {M K q j : ℕ} {δ t : ℝ} {events : List ℝ}
    {start : ℕ → ℝ} (hK : K ≤ M) (hδ : 0 ≤ δ)
    (hread : SerialReads M K q δ events t start) (hj : j < q) :
    earliestReadStart M K δ events j ≤ start j := by
  have hprefix := serialReads_truncate hread hδ hj
  have hdeadline : 0 ≤ start j + δ := add_nonneg (hread.nonneg j hj) hδ
  have hz := capacityFits_bound_slots ((serialReads_exists_iff hK hδ hdeadline).mp
    ⟨start, hprefix⟩).2
  exact sub_le_iff_le_add.mpr ((serialReads_earliest_iff hK hδ hdeadline hz).mp
    ⟨start, hprefix⟩)

private theorem exists_optimal_prefix {M K q : ℕ} {δ : ℝ} {events : List ℝ}
    (hK : K ≤ M) (hδ : 0 ≤ δ) (hz : K + q ≤ M + events.length) :
    ∃ start, SerialReads M K q δ events (earliestReadCompletion M K δ events q) start := by
  have hdeadline : 0 ≤ earliestReadCompletion M K δ events q :=
    (mul_nonneg (Nat.cast_nonneg _) hδ).trans (le_max_left _ _)
  exact (serialReads_earliest_iff hK hδ hdeadline hz).mpr le_rfl

/-- The componentwise earliest starts constitute one feasible serial plan. -/
theorem earliestReadPlan {M K q : ℕ} {δ : ℝ} {events : List ℝ}
    (hK : K ≤ M) (hδ : 0 ≤ δ) (hz : K + q ≤ M + events.length) :
    SerialReads M K q δ events (earliestReadCompletion M K δ events q)
      (earliestReadStart M K δ events) := by
  obtain ⟨optimal, hopt⟩ := exists_optimal_prefix hK hδ hz
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j _
    have hj : (1 : ℝ) ≤ ((j + 1 : ℕ) : ℝ) :=
      Nat.cast_le.mpr (Nat.succ_le_succ (Nat.zero_le j))
    have hmul := mul_le_mul_of_nonneg_right hj hδ
    rw [one_mul] at hmul
    exact sub_nonneg.mpr (hmul.trans (le_max_left _ _))
  · intro j hj
    exact (add_le_add (earliestReadStart_le_of_feasible hK hδ hopt hj) le_rfl).trans
      (hopt.finish j hj)
  · intro j hj
    have hzj : K + (j + 1) ≤ M + events.length := by omega
    obtain ⟨prefixStarts, hp⟩ := exists_optimal_prefix hK hδ hzj
    have hlast : prefixStarts j ≤ earliestReadStart M K δ events j :=
      le_sub_iff_add_le.mpr (hp.finish j (by omega))
    exact (hp.slots j (by omega)).trans
      (Nat.add_le_add_left (releasedBy_mono_time hlast events) (M - K))
  · intro j hj
    have hzj : K + (j + 1 + 1) ≤ M + events.length := by omega
    obtain ⟨prefixStarts, hp⟩ := exists_optimal_prefix hK hδ hzj
    have hlast : prefixStarts (j + 1) ≤ earliestReadStart M K δ events (j + 1) :=
      le_sub_iff_add_le.mpr (hp.finish (j + 1) (by omega))
    exact (add_le_add (earliestReadStart_le_of_feasible (j := j) hK hδ hp (by omega)) le_rfl).trans
      ((hp.consecutive j (by omega)).trans hlast)

/--
For one fixed release history, the same earliest serial plan meets every
prefix deadline which any serial plan could meet on that history.
-/
theorem earliestReadPlan_meets_deadlines {ι : Type*} {M K : ℕ} {δ : ℝ} {events : List ℝ}
    (hK : K ≤ M) (hδ : 0 ≤ δ) (q : ι → ℕ) (t : ι → ℝ) (ht : ∀ i, 0 ≤ t i)
    (hfeasible : ∀ i, ∃ start, SerialReads M K (q i) δ events (t i) start) :
    ∀ i, SerialReads M K (q i) δ events (t i) (earliestReadStart M K δ events) := by
  intro i
  have hz := capacityFits_bound_slots ((serialReads_exists_iff hK hδ (ht i)).mp (hfeasible i)).2
  have htime := (serialReads_earliest_iff hK hδ (ht i) hz).mp (hfeasible i)
  have hp := earliestReadPlan hK hδ hz
  exact ⟨hp.nonneg, fun j hj => (hp.finish j hj).trans htime, hp.slots, hp.consecutive⟩

end

end KVCache
