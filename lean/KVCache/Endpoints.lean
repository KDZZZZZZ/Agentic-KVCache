import KVCache.FixedOrder

/-!
# Fixed-order feasibility and retention endpoints

This module works with the prefix inequalities of Eqs. (3)–(5). The recovery
vector contains time zero at index 0 and request `i`'s time at index `i + 1`.
-/

namespace KVCache.Snapshot

/-- Number of reads needed by the first `i` requests after cutoff retention. -/
def cumulativeReads (s : Snapshot) (K i : ℕ) : ℕ :=
  s.pages i - min K (s.warm i)

/-- Retention and read reservations together, counting released slots as well. -/
def cumulativeReservations (s : Snapshot) (K i : ℕ) : ℕ :=
  s.pages i + (K - s.warm i)

theorem cumulativeReservations_eq (s : Snapshot) (K i : ℕ) :
    s.cumulativeReservations K i = K + s.cumulativeReads K i := by
  have h := s.warm_le_pages i
  unfold cumulativeReservations cumulativeReads
  omega

/-- Eq. (5) as inequalities, allowing later recovery than the componentwise minimum. -/
structure PrefixFeasible (s : Snapshot) (K : ℕ) (a : ℕ → ℝ) : Prop where
  retained_le : K ≤ s.warm s.count
  zero : a 0 = 0
  monotone : Monotone a
  tool_ready : ∀ i < s.count, (s.job i).ready ≤ a (i + 1)
  bandwidth : ∀ i < s.count, (s.cumulativeReads K (i + 1) : ℝ) * s.pageTime ≤ a (i + 1)
  capacity : ∀ i < s.count, capacityFits s.memory s.pageTime (s.releases a i)
    (s.cumulativeReservations K (i + 1)) (a (i + 1))

private theorem PrefixFeasible.nonneg {s : Snapshot} {K : ℕ} {a : ℕ → ℝ}
    (h : s.PrefixFeasible K a) (i : ℕ) : 0 ≤ a i :=
  h.zero ▸ h.monotone (Nat.zero_le i)

private theorem OptimisticProfile.nonneg_at {s : Snapshot} {b : ℕ → ℝ}
    (h : s.OptimisticProfile b) (i : ℕ) : 0 ≤ b i :=
  h.zero ▸ h.mono (Nat.zero_le i)

private theorem releasedBy_earlier_recovery (s : Snapshot) {a a' : ℕ → ℝ} (i : ℕ)
    (earlier : ∀ j ≤ i, a' j ≤ a j) (deadline : ℝ) :
    releasedBy (s.releases a i) deadline ≤ releasedBy (s.releases a' i) deadline := by
  induction i with
  | zero => rfl
  | succ i ih =>
    simp only [releases, releasedBy_append]
    apply Nat.add_le_add (ih (fun j hj => earlier j (Nat.le.step hj)))
    by_cases hLate : a (i + 1) + (s.job i).hold ≤ deadline
    · have hEarly : a' (i + 1) + (s.job i).hold ≤ deadline := by
        linarith [earlier (i + 1) le_rfl]
      simp [releasedBy, hLate, hEarly]
    · simp [releasedBy, List.filter_replicate, hLate]

private theorem capacityFits_earlier_recovery (s : Snapshot) {a a' : ℕ → ℝ} {i z : ℕ}
    {t : ℝ} (earlier : ∀ j ≤ i, a' j ≤ a j)
    (hfit : capacityFits s.memory s.pageTime (s.releases a i) z t) :
    capacityFits s.memory s.pageTime (s.releases a' i) z t := by
  intro h hh
  exact (hfit h hh).trans (s.releasedBy_earlier_recovery i earlier _)

private theorem releases_eq_of_prefix_eq (s : Snapshot) {a a' : ℕ → ℝ} (i : ℕ)
    (heq : ∀ j ≤ i, a' j = a j) : s.releases a' i = s.releases a i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    simp only [releases, ih (fun j hj => heq j (Nat.le.step hj)), heq (i + 1) le_rfl]

/-- The optimistic times in Eq. (6) are lower bounds on every feasible vector. -/
theorem optimisticTime_le_of_prefixFeasible (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) (i : ℕ) (hi : i ≤ s.count) : s.optimisticTime i ≤ a i := by
  induction i using Nat.strong_induction_on with
  | ind j ih =>
    cases j with
    | zero => rw [s.optimisticTime_profile.zero, ha.zero]
    | succ i =>
      have hi' : i < s.count := by omega
      have hp : s.optimisticTime i ≤ a (i + 1) :=
        (ih i (by omega) (by omega)).trans (ha.monotone (by omega))
      have hr : s.pages (i + 1) - s.warm (i + 1) ≤ s.cumulativeReads K (i + 1) := by
        unfold cumulativeReads
        omega
      have hBand := (mul_le_mul_of_nonneg_right (show
          ((s.pages (i + 1) - s.warm (i + 1) : ℕ) : ℝ) ≤
            (s.cumulativeReads K (i + 1) : ℝ) by exact_mod_cast hr)
          s.pageTime_pos.le).trans (ha.bandwidth i hi')
      have hRank : s.pages (i + 1) ≤ s.cumulativeReservations K (i + 1) := by
        unfold cumulativeReservations
        omega
      have hFit := capacityFits_mono_target s.pageTime_pos.le hRank (ha.capacity i hi')
      have hEarly := s.capacityFits_earlier_recovery (a' := s.optimisticTime)
        (fun j hj => ih j (by omega) (by omega)) hFit
      have hCap := (capacityFits_iff_capacityTime_le
          (s.rank_available s.optimisticTime hi') (ha.nonneg (i + 1))).1 hEarly
      rw [s.optimisticTime_step, nextOptimistic]
      exact max_le hp (max_le (ha.tool_ready i hi') (max_le hBand hCap))

private theorem bandwidth_iff_bandNeed_le (s : Snapshot) {b : ℕ → ℝ}
    (hb : s.OptimisticProfile b) (K : ℕ) {i : ℕ} (hi : i < s.count) :
    (s.cumulativeReads K (i + 1) : ℝ) * s.pageTime ≤ b (i + 1) ↔ s.bandNeed b i ≤ K := by
  have hCold := (s.reads_le_floor_iff (hb.nonneg_at (i + 1))).2 (hb.bandwidth i hi)
  rw [← s.reads_le_floor_iff (hb.nonneg_at (i + 1))]
  unfold cumulativeReads bandNeed
  omega

private theorem capacity_iff_le_capLimit (s : Snapshot) {b : ℕ → ℝ}
    (hb : s.OptimisticProfile b) (K : ℕ) {i : ℕ} (hi : i < s.count) :
    capacityFits s.memory s.pageTime (s.releases b i)
        (s.cumulativeReservations K (i + 1)) (b (i + 1)) ↔ K ≤ s.capLimit b i := by
  have hPages := s.le_maxSlots b (hb.capacity i hi)
  constructor
  · intro h
    have hRank := s.le_maxSlots b h
    unfold cumulativeReservations at hRank
    unfold capLimit
    omega
  · intro hK
    apply capacityFits_mono_target s.pageTime_pos.le _ (s.maxSlots_fits b i)
    unfold capLimit at hK
    unfold cumulativeReservations
    omega

/-- Lemma 2. The optimistic vector is feasible exactly for the integer interval `[L,U]`. -/
theorem prefixFeasible_optimistic_iff (s : Snapshot) (K : ℕ) :
    s.PrefixFeasible K s.optimisticTime ↔
      s.lower s.optimisticTime s.count ≤ K ∧ K ≤ s.upper s.optimisticTime s.count := by
  let b := s.optimisticTime
  have hb := s.optimisticTime_profile
  constructor
  · intro h
    exact ⟨(s.lower_le_iff b s.count K).2
        (fun i hi => (s.bandwidth_iff_bandNeed_le hb K hi).1 (h.bandwidth i hi)),
      (s.le_upper_iff b s.count K).2 ⟨h.retained_le,
        fun i hi => (s.capacity_iff_le_capLimit hb K hi).1 (h.capacity i hi)⟩⟩
  · rintro ⟨hL, hU⟩
    obtain ⟨hTotal, hCaps⟩ := (s.le_upper_iff b s.count K).1 hU
    have hBands := (s.lower_le_iff b s.count K).1 hL
    exact ⟨hTotal, hb.zero, hb.mono, hb.ready,
      fun i hi => (s.bandwidth_iff_bandNeed_le hb K hi).2 (hBands i hi),
      fun i hi => (s.capacity_iff_le_capLimit hb K hi).2 (hCaps i hi)⟩

/-- Above `L`, one may retain `L` pages while keeping the entire recovery vector. -/
theorem lower_preserves_prefixFeasible (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) (hK : s.lower s.optimisticTime s.count ≤ K) :
    s.PrefixFeasible (s.lower s.optimisticTime s.count) a := by
  let L := s.lower s.optimisticTime s.count
  have hb := s.optimisticTime_profile
  have hBands := (s.lower_le_iff s.optimisticTime s.count L).1 le_rfl
  refine ⟨hK.trans ha.retained_le, ha.zero, ha.monotone, ha.tool_ready, ?_, ?_⟩
  · intro i hi
    exact ((s.bandwidth_iff_bandNeed_le hb L hi).2 (hBands i hi)).trans
      (s.optimisticTime_le_of_prefixFeasible ha (i + 1) (by omega))
  · intro i hi
    apply capacityFits_mono_target s.pageTime_pos.le _ (ha.capacity i hi)
    unfold cumulativeReservations
    omega

/-- Recovery profile after raising retention to `U`, making the initial small
warm-prefix segment optimistic and keeping the remaining recovery times. -/
noncomputable def upperRecovery (s : Snapshot) (a : ℕ → ℝ) (i : ℕ) : ℝ :=
  if i ≤ s.count ∧ s.warm i ≤ s.upper s.optimisticTime s.count then
    s.optimisticTime i
  else
    a i

private theorem upperRecovery_eq_optimistic (s : Snapshot) (a : ℕ → ℝ) {i : ℕ}
    (hi : i ≤ s.count) (hWarm : s.warm i ≤ s.upper s.optimisticTime s.count) :
    s.upperRecovery a i = s.optimisticTime i := by
  simp [upperRecovery, hi, hWarm]

theorem upperRecovery_le (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) (i : ℕ) : s.upperRecovery a i ≤ a i := by
  unfold upperRecovery
  split
  · rename_i h
    exact s.optimisticTime_le_of_prefixFeasible ha i h.1
  · exact le_rfl

/-- Below `U`, increasing retention to `U` has a componentwise no-later recovery vector. -/
theorem upperRecovery_prefixFeasible (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) (hK : K ≤ s.upper s.optimisticTime s.count) :
    s.PrefixFeasible (s.upper s.optimisticTime s.count) (s.upperRecovery a) := by
  let U := s.upper s.optimisticTime s.count
  have hb := s.optimisticTime_profile
  obtain ⟨hTotal, hCaps⟩ := (s.le_upper_iff s.optimisticTime s.count U).1 le_rfl
  refine ⟨hTotal, ?_, ?_, ?_, ?_, ?_⟩
  · rw [s.upperRecovery_eq_optimistic a (Nat.zero_le _) (by change 0 ≤ U; omega), hb.zero]
  · intro i j hij
    by_cases hj : j ≤ s.count ∧ s.warm j ≤ U
    · rw [s.upperRecovery_eq_optimistic a (hij.trans hj.1) ((s.warm_mono hij).trans hj.2),
        s.upperRecovery_eq_optimistic a hj.1 hj.2]
      exact hb.mono hij
    · rw [show s.upperRecovery a j = a j from ite_eq_right hj]
      exact (s.upperRecovery_le ha i).trans (ha.monotone hij)
  · intro i hi
    unfold upperRecovery
    split
    · exact hb.ready i hi
    · exact ha.tool_ready i hi
  · intro i hi
    by_cases hWarm : s.warm (i + 1) ≤ U
    · have hRead : s.cumulativeReads U (i + 1) = s.pages (i + 1) - s.warm (i + 1) := by
        unfold cumulativeReads
        rw [min_eq_right hWarm]
      rw [hRead, s.upperRecovery_eq_optimistic a (by omega) hWarm]
      exact hb.bandwidth i hi
    · have hRead : s.cumulativeReads U (i + 1) ≤ s.cumulativeReads K (i + 1) := by
        unfold cumulativeReads
        omega
      have hTime : s.upperRecovery a (i + 1) = a (i + 1) :=
        ite_eq_right (fun h => hWarm h.2)
      rw [hTime]
      exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hRead) s.pageTime_pos.le).trans
        (ha.bandwidth i hi)
  · intro i hi
    by_cases hWarm : s.warm (i + 1) ≤ U
    · have hPrefix (j : ℕ) (hj : j ≤ i) : s.upperRecovery a j = s.optimisticTime j :=
        s.upperRecovery_eq_optimistic a (by omega) ((s.warm_mono (by omega)).trans hWarm)
      rw [s.upperRecovery_eq_optimistic a (by omega) hWarm,
        s.releases_eq_of_prefix_eq i hPrefix]
      exact (s.capacity_iff_le_capLimit hb U hi).2 (hCaps i hi)
    · have hTime : s.upperRecovery a (i + 1) = a (i + 1) :=
        ite_eq_right (fun h => hWarm h.2)
      have hRank : s.cumulativeReservations U (i + 1) = s.cumulativeReservations K (i + 1) := by
        unfold cumulativeReservations
        omega
      rw [hTime, hRank]
      exact s.capacityFits_earlier_recovery (fun j _ => s.upperRecovery_le ha j) (ha.capacity i hi)

/-- Theorem 2, in its componentwise dominance form, over the prefix inequalities. -/
theorem endpoint_dominates (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) :
    let L := s.lower s.optimisticTime s.count
    let U := s.upper s.optimisticTime s.count
    ∃ (E : ℕ) (a' : ℕ → ℝ),
      (if L ≤ U then E = U else E = U ∨ E = L) ∧
      s.PrefixFeasible E a' ∧ ∀ i ≤ s.count, a' i ≤ a i := by
  let L := s.lower s.optimisticTime s.count
  let U := s.upper s.optimisticTime s.count
  change ∃ (E : ℕ) (a' : ℕ → ℝ),
    (if L ≤ U then E = U else E = U ∨ E = L) ∧
      s.PrefixFeasible E a' ∧ ∀ i ≤ s.count, a' i ≤ a i
  have hAdj : L ≤ U + 1 := s.adjacent
  by_cases hLU : L ≤ U
  · exact ⟨U, s.optimisticTime, by simp [hLU],
      (s.prefixFeasible_optimistic_iff U).2 ⟨hLU, le_rfl⟩,
      s.optimisticTime_le_of_prefixFeasible ha⟩
  · by_cases hK : K ≤ U
    · exact ⟨U, s.upperRecovery a, by simp [hLU], s.upperRecovery_prefixFeasible ha hK,
        fun i _ => s.upperRecovery_le ha i⟩
    · exact ⟨L, a, by simp [hLU], s.lower_preserves_prefixFeasible ha (by omega),
        fun _ _ => le_rfl⟩

/-- Eq. (5) has no infinite capacity term exactly when all cumulative ranks
are available from the initial slots and the preceding releases. -/
def ReservationFeasible (s : Snapshot) (K : ℕ) : Prop :=
  K ≤ s.warm s.count ∧ ∀ i < s.count,
    s.cumulativeReservations K (i + 1) ≤ s.memory + s.pages i

theorem reservationFeasible_of_prefixFeasible (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) : s.ReservationFeasible K := by
  refine ⟨ha.retained_le, fun i hi => ?_⟩
  simpa only [releases_length] using capacityFits_bound_slots (ha.capacity i hi)

private noncomputable def nextRecovery (s : Snapshot) (K i : ℕ) (prev : ℝ)
    (history : List ℝ) : ℝ :=
  max prev (max (s.job i).ready (max
    ((s.cumulativeReads K (i + 1) : ℝ) * s.pageTime)
    (capacityTime s.memory s.pageTime history (s.cumulativeReservations K (i + 1)))))

private noncomputable def recoveryState (s : Snapshot) (K : ℕ) : ℕ → ℝ × List ℝ
  | 0 => (0, [])
  | i + 1 =>
    let (prev, history) := s.recoveryState K i
    let next := s.nextRecovery K i prev history
    (next, history ++ List.replicate (s.job i).pages (next + (s.job i).hold))

/-- Eq. (5), evaluated when the reservation ranks are finite. -/
noncomputable def recoveryTime (s : Snapshot) (K i : ℕ) : ℝ := (s.recoveryState K i).1

private theorem recoveryState_history (s : Snapshot) (K i : ℕ) :
    (s.recoveryState K i).2 = s.releases (s.recoveryTime K) i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    change (s.recoveryState K i).2 ++ List.replicate (s.job i).pages
      (s.recoveryTime K (i + 1) + (s.job i).hold) = s.releases (s.recoveryTime K) (i + 1)
    rw [ih, releases]

private theorem recoveryTime_step (s : Snapshot) (K i : ℕ) :
    s.recoveryTime K (i + 1) =
      s.nextRecovery K i (s.recoveryTime K i) (s.releases (s.recoveryTime K) i) := by
  rw [← s.recoveryState_history K i]
  rfl

theorem recoveryTime_prefixFeasible (s : Snapshot) {K : ℕ} (hk : s.ReservationFeasible K) :
    s.PrefixFeasible K (s.recoveryTime K) := by
  refine ⟨hk.1, rfl, monotone_nat_of_le_succ ?_, ?_, ?_, ?_⟩
  · intro i
    rw [s.recoveryTime_step, nextRecovery]
    exact le_max_left _ _
  · intro i _
    rw [s.recoveryTime_step, nextRecovery]
    exact (le_max_left _ _).trans (le_max_right _ _)
  · intro i _
    rw [s.recoveryTime_step, nextRecovery]
    exact (le_max_left _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
  · intro i hi
    have hRank : s.cumulativeReservations K (i + 1) ≤
        s.memory + (s.releases (s.recoveryTime K) i).length := by simpa using hk.2 i hi
    apply capacityFits_mono_time _ (capacityFits_at_capacityTime hRank)
    rw [s.recoveryTime_step, nextRecovery]
    exact (le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _))

/-- The Eq. (5) recurrence attains the componentwise earliest feasible times. -/
theorem recoveryTime_le_of_prefixFeasible (s : Snapshot) {K : ℕ} {a : ℕ → ℝ}
    (ha : s.PrefixFeasible K a) (i : ℕ) (hi : i ≤ s.count) : s.recoveryTime K i ≤ a i := by
  induction i using Nat.strong_induction_on with
  | ind j ih =>
    cases j with
    | zero => rw [ha.zero]; exact le_rfl
    | succ i =>
      have hi' : i < s.count := by omega
      have hPrev := (ih i (by omega) (by omega)).trans (ha.monotone (show i ≤ i + 1 by omega))
      have hFit := s.capacityFits_earlier_recovery (a' := s.recoveryTime K)
        (fun j hj => ih j (by omega) (by omega)) (ha.capacity i hi')
      have hCap := (capacityFits_iff_capacityTime_le
        (capacityFits_bound_slots hFit) (ha.nonneg (i + 1))).1 hFit
      rw [s.recoveryTime_step, nextRecovery]
      exact max_le hPrev (max_le (ha.tool_ready i hi') (max_le (ha.bandwidth i hi') hCap))

theorem reservationFeasible_iff_exists_prefixFeasible (s : Snapshot) (K : ℕ) :
    s.ReservationFeasible K ↔ ∃ a, s.PrefixFeasible K a :=
  ⟨fun h => ⟨s.recoveryTime K, s.recoveryTime_prefixFeasible h⟩,
    fun ⟨_, ha⟩ => s.reservationFeasible_of_prefixFeasible ha⟩

theorem reservationFeasible_zero (s : Snapshot) : s.ReservationFeasible 0 := by
  refine ⟨Nat.zero_le _, fun i hi => ?_⟩
  simpa [cumulativeReservations] using s.rank_available s.optimisticTime hi

/-- Total additional waiting over the first i requests. -/
noncomputable def prefixWait (s : Snapshot) (a : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | i + 1 => s.prefixWait a i + (a (i + 1) - (s.job i).ready)

theorem prefixWait_mono (s : Snapshot) {a a' : ℕ → ℝ} (i : ℕ)
    (h : ∀ j ≤ i, a' j ≤ a j) : s.prefixWait a' i ≤ s.prefixWait a i := by
  induction i with
  | zero => exact le_rfl
  | succ i ih =>
    have hp := ih (fun j hj => h j (Nat.le.step hj))
    have ht := h (i + 1) le_rfl
    simp only [prefixWait]
    linarith

/-- The fixed-order objective in Eq. (9). The witness attains the minimum
and lies at U in the overlapping case or at one of the two endpoints otherwise. -/
theorem endpoint_attains_minimum (s : Snapshot) :
    let L := s.lower s.optimisticTime s.count
    let U := s.upper s.optimisticTime s.count
    ∃ E, (if L ≤ U then E = U else E = U ∨ E = L) ∧
      s.PrefixFeasible E (s.recoveryTime E) ∧
      (U < L → s.ReservationFeasible L →
        s.prefixWait (s.recoveryTime L) s.count ≤ s.prefixWait (s.recoveryTime U) s.count →
        E = L) ∧ ∀ K a, s.PrefixFeasible K a →
        s.prefixWait (s.recoveryTime E) s.count ≤ s.prefixWait a s.count := by
  let L := s.lower s.optimisticTime s.count
  let U := s.upper s.optimisticTime s.count
  change ∃ E, (if L ≤ U then E = U else E = U ∨ E = L) ∧
    s.PrefixFeasible E (s.recoveryTime E) ∧
    (U < L → s.ReservationFeasible L →
      s.prefixWait (s.recoveryTime L) s.count ≤ s.prefixWait (s.recoveryTime U) s.count →
      E = L) ∧ ∀ K a, s.PrefixFeasible K a →
      s.prefixWait (s.recoveryTime E) s.count ≤ s.prefixWait a s.count
  have hU : s.ReservationFeasible U := s.reservationFeasible_of_prefixFeasible
    (s.upperRecovery_prefixFeasible (s.recoveryTime_prefixFeasible s.reservationFeasible_zero)
      (Nat.zero_le _))
  by_cases hLU : L ≤ U
  · have hB := (s.prefixFeasible_optimistic_iff U).2 ⟨hLU, le_rfl⟩
    exact ⟨U, by simp [hLU], s.recoveryTime_prefixFeasible hU,
      fun hlt => (not_lt_of_ge hLU hlt).elim, fun K a ha =>
      (s.prefixWait_mono s.count (s.recoveryTime_le_of_prefixFeasible hB)).trans
        (s.prefixWait_mono s.count (s.optimisticTime_le_of_prefixFeasible ha))⟩
  · obtain ⟨E, hE, hRankE, hCostU, hCostL, hPreferL⟩ : ∃ E, (E = U ∨ E = L) ∧
        s.ReservationFeasible E ∧
        s.prefixWait (s.recoveryTime E) s.count ≤ s.prefixWait (s.recoveryTime U) s.count ∧
        (s.ReservationFeasible L →
          s.prefixWait (s.recoveryTime E) s.count ≤ s.prefixWait (s.recoveryTime L) s.count) ∧
        (s.ReservationFeasible L →
          s.prefixWait (s.recoveryTime L) s.count ≤ s.prefixWait (s.recoveryTime U) s.count →
          E = L) := by
      by_cases hBest : s.ReservationFeasible L ∧
          s.prefixWait (s.recoveryTime L) s.count ≤ s.prefixWait (s.recoveryTime U) s.count
      · exact ⟨L, Or.inr rfl, hBest.1, hBest.2, fun _ => le_rfl, fun _ _ => rfl⟩
      · exact ⟨U, Or.inl rfl, hU, le_rfl,
          fun hL => le_of_not_ge (fun hCost => hBest ⟨hL, hCost⟩),
          fun hL hCost => (hBest ⟨hL, hCost⟩).elim⟩
    refine ⟨E, by simpa [hLU] using hE, s.recoveryTime_prefixFeasible hRankE, fun _ => hPreferL, ?_⟩
    intro K a ha
    obtain ⟨F, b, hF, hb, hEarlier⟩ := s.endpoint_dominates ha
    change (if L ≤ U then F = U else F = U ∨ F = L) at hF
    rw [ite_eq_right hLU] at hF
    have hCostF := (s.prefixWait_mono s.count (s.recoveryTime_le_of_prefixFeasible hb)).trans
      (s.prefixWait_mono s.count hEarlier)
    rcases hF with rfl | rfl
    · exact hCostU.trans hCostF
    · exact (hCostL (s.reservationFeasible_of_prefixFeasible hb)).trans hCostF

end KVCache.Snapshot
