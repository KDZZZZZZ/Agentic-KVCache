import KVCache.Capacity
import KVCache.Retention
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Floor.Semiring
import Mathlib.Data.Nat.Find
import Mathlib.Tactic.Linarith

/-! The fixed-order snapshot in §3 and the optimistic bounds in Eqs. (6)–(8).
Requests are zero-indexed; a prefix of length i contains requests 0 through i-1. -/

namespace KVCache

open Retention (prefixSum)

private theorem prefixSum_mono (f : ℕ → ℕ) : Monotone (prefixSum f) :=
  fun _ _ hij => Retention.prefixSum_mono f hij

structure Request where
  pages : ℕ
  resident : ℕ
  ready : ℝ
  hold : ℝ
  resident_le_pages : resident ≤ pages
  ready_nonneg : 0 ≤ ready
  hold_nonneg : 0 ≤ hold

structure Snapshot where
  count : ℕ
  memory : ℕ
  pageTime : ℝ
  job : ℕ → Request
  pageTime_pos : 0 < pageTime
  pages_fit : ∀ i < count, (job i).pages ≤ memory
  initially_fits : prefixSum (fun i => (job i).resident) count ≤ memory

namespace Snapshot

def pages (s : Snapshot) : ℕ → ℕ := prefixSum fun i => (s.job i).pages

def warm (s : Snapshot) : ℕ → ℕ := prefixSum fun i => (s.job i).resident

private def cold (s : Snapshot) : ℕ → ℕ :=
  prefixSum fun i => (s.job i).pages - (s.job i).resident

private theorem warm_add_cold (s : Snapshot) (i : ℕ) :
    s.warm i + s.cold i = s.pages i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    simp only [warm, cold, pages, prefixSum] at ih ⊢
    have h := (s.job i).resident_le_pages
    omega

theorem warm_le_pages (s : Snapshot) (i : ℕ) : s.warm i ≤ s.pages i := by
  have h := s.warm_add_cold i
  omega

theorem warm_mono (s : Snapshot) : Monotone s.warm := prefixSum_mono _

private theorem pages_growth (s : Snapshot) {i j : ℕ} (h : i ≤ j) :
    s.pages i + s.warm j ≤ s.pages j + s.warm i := by
  have hi := s.warm_add_cold i
  have hj := s.warm_add_cold j
  have hc : s.cold i ≤ s.cold j := prefixSum_mono _ h
  omega

def releases (s : Snapshot) (times : ℕ → ℝ) : ℕ → List ℝ
  | 0 => []
  | i + 1 => s.releases times i ++ List.replicate (s.job i).pages (times (i + 1) + (s.job i).hold)

@[simp] theorem releases_length (s : Snapshot) (times : ℕ → ℝ) (i : ℕ) :
    (s.releases times i).length = s.pages i := by
  induction i with
  | zero => rfl
  | succ i ih => simp [releases, pages, prefixSum, show _ = s.pages i from ih]

private theorem releases_extend_after (s : Snapshot) {times : ℕ → ℝ} (hm : Monotone times)
    {i j : ℕ} (hij : i ≤ j) :
    ∃ extra, s.releases times j = s.releases times i ++ extra ∧
      ∀ x ∈ extra, times (i + 1) ≤ x := by
  induction j generalizing i with
  | zero =>
    have : i = 0 := by omega
    subst i
    exact ⟨[], rfl, by simp⟩
  | succ j ih =>
    rcases Nat.eq_or_lt_of_le hij with heq | hlt
    · subst i
      exact ⟨[], by simp, by simp⟩
    · obtain ⟨extra, heq, hlate⟩ := ih (Nat.le_of_lt_succ hlt)
      refine ⟨extra ++ List.replicate (s.job j).pages (times (j + 1) + (s.job j).hold),
        ?_, ?_⟩
      · simp only [releases, heq, List.append_assoc]
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hlate x hx
        · have hTime : times (i + 1) ≤ times (j + 1) := hm (by omega)
          have hHold := (s.job j).hold_nonneg
          have hEq := (List.mem_replicate.mp hx).2
          rw [hEq]
          linarith

theorem rank_available (s : Snapshot) (times : ℕ → ℝ) {i : ℕ} (hi : i < s.count) :
    s.pages (i + 1) ≤ s.memory + (s.releases times i).length := by
  rw [releases_length]
  have hf := s.pages_fit i hi
  simp only [pages, prefixSum]
  omega

noncomputable def nextOptimistic (s : Snapshot) (i : ℕ) (prev : ℝ)
    (history : List ℝ) : ℝ :=
  max prev (max (s.job i).ready (max
    (((s.pages (i + 1) - s.warm (i + 1) : ℕ) : ℝ) * s.pageTime)
    (capacityTime s.memory s.pageTime history (s.pages (i + 1)))))

private noncomputable def optimisticState (s : Snapshot) : ℕ → ℝ × List ℝ
  | 0 => (0, [])
  | i + 1 =>
    let (prev, history) := s.optimisticState i
    let next := s.nextOptimistic i prev history
    (next, history ++ List.replicate (s.job i).pages (next + (s.job i).hold))

/-- Eq. (6), using the finite capacity term on the releases of earlier requests. -/
noncomputable def optimisticTime (s : Snapshot) (i : ℕ) : ℝ := (s.optimisticState i).1

private theorem optimisticState_history (s : Snapshot) (i : ℕ) :
    (s.optimisticState i).2 = s.releases s.optimisticTime i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    change (s.optimisticState i).2 ++ List.replicate (s.job i).pages
      (s.optimisticTime (i + 1) + (s.job i).hold) = s.releases s.optimisticTime (i + 1)
    rw [ih, releases]

theorem optimisticTime_step (s : Snapshot) (i : ℕ) :
    s.optimisticTime (i + 1) =
      s.nextOptimistic i (s.optimisticTime i) (s.releases s.optimisticTime i) := by
  rw [← s.optimisticState_history i]
  rfl

/-- The hypotheses used by the endpoint argument, supplied by Eq. (6). -/
structure OptimisticProfile (s : Snapshot) (b : ℕ → ℝ) : Prop where
  zero : b 0 = 0
  mono : Monotone b
  ready : ∀ i < s.count, (s.job i).ready ≤ b (i + 1)
  bandwidth : ∀ i < s.count,
    ((s.pages (i + 1) - s.warm (i + 1) : ℕ) : ℝ) * s.pageTime ≤ b (i + 1)
  capacity : ∀ i < s.count,
    capacityFits s.memory s.pageTime (s.releases b i) (s.pages (i + 1)) (b (i + 1))

theorem OptimisticProfile.nonneg {s : Snapshot} {b : ℕ → ℝ}
    (hb : s.OptimisticProfile b) (i : ℕ) : 0 ≤ b i :=
  hb.zero ▸ hb.mono (Nat.zero_le i)

theorem optimisticTime_profile (s : Snapshot) : s.OptimisticProfile s.optimisticTime := by
  refine ⟨rfl, monotone_nat_of_le_succ ?_, ?_, ?_, ?_⟩
  · intro i
    rw [s.optimisticTime_step, nextOptimistic]
    exact le_max_left _ _
  · intro i _
    rw [s.optimisticTime_step, nextOptimistic]
    exact (le_max_left _ _).trans (le_max_right _ _)
  · intro i _
    rw [s.optimisticTime_step, nextOptimistic]
    exact (le_max_left _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
  · intro i hi
    apply capacityFits_mono_time _ (capacityFits_at_capacityTime (s.rank_available s.optimisticTime hi))
    rw [s.optimisticTime_step, nextOptimistic]
    exact (le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _))

noncomputable def maxSlots (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) : ℕ := by
  classical
  exact Nat.findGreatest
    (fun z => capacityFits s.memory s.pageTime (s.releases b i) z (b (i + 1)))
    (s.memory + (s.releases b i).length)

theorem le_maxSlots (s : Snapshot) (b : ℕ → ℝ) {i z : ℕ}
    (hz : capacityFits s.memory s.pageTime (s.releases b i) z (b (i + 1))) :
    z ≤ s.maxSlots b i := by
  classical
  exact Nat.le_findGreatest (capacityFits_bound_slots hz) hz

theorem maxSlots_fits (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) :
    capacityFits s.memory s.pageTime (s.releases b i) (s.maxSlots b i) (b (i + 1)) := by
  classical
  exact Nat.findGreatest_spec
    (P := fun z => capacityFits s.memory s.pageTime (s.releases b i) z (b (i + 1)))
    (Nat.le_add_right s.memory (s.releases b i).length)
    (show capacityFits s.memory s.pageTime (s.releases b i) s.memory (b (i + 1)) by
      intro h hh
      omega)

private theorem memory_le_maxSlots (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) :
    s.memory ≤ s.maxSlots b i := by
  apply s.le_maxSlots b
  intro h hh
  omega

private theorem no_capacity_after_maxSlots (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) :
    ¬capacityFits s.memory s.pageTime (s.releases b i) (s.maxSlots b i + 1) (b (i + 1)) :=
  fun h => Nat.not_succ_le_self _ (s.le_maxSlots b h)

noncomputable def bandNeed (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) : ℕ :=
  s.pages (i + 1) - ⌊b (i + 1) / s.pageTime⌋₊

noncomputable def capLimit (s : Snapshot) (b : ℕ → ℝ) (i : ℕ) : ℕ :=
  s.warm (i + 1) + (s.maxSlots b i - s.pages (i + 1))

noncomputable def lower (s : Snapshot) (b : ℕ → ℝ) : ℕ → ℕ
  | 0 => 0
  | i + 1 => max (s.lower b i) (s.bandNeed b i)

noncomputable def upper (s : Snapshot) (b : ℕ → ℝ) : ℕ → ℕ
  | 0 => s.warm s.count
  | i + 1 => min (s.upper b i) (s.capLimit b i)

theorem lower_le_iff (s : Snapshot) (b : ℕ → ℝ) (n K : ℕ) :
    s.lower b n ≤ K ↔ ∀ i < n, s.bandNeed b i ≤ K := by
  induction n with
  | zero => simp [lower]
  | succ n ih =>
    rw [lower, max_le_iff, ih]
    constructor
    · rintro ⟨h, hn⟩ i hi
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl | hlt
      · exact hn
      · exact h i hlt
    · intro h
      exact ⟨fun i hi => h i (by omega), h n (by omega)⟩

theorem le_upper_iff (s : Snapshot) (b : ℕ → ℝ) (n K : ℕ) :
    K ≤ s.upper b n ↔ K ≤ s.warm s.count ∧ ∀ i < n, K ≤ s.capLimit b i := by
  induction n with
  | zero => simp [upper]
  | succ n ih =>
    rw [upper, le_min_iff, ih]
    constructor
    · rintro ⟨⟨hTotal, h⟩, hn⟩
      refine ⟨hTotal, fun i hi => ?_⟩
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl | hlt
      · exact hn
      · exact h i hlt
    · rintro ⟨hTotal, h⟩
      exact ⟨⟨hTotal, fun i hi => h i (by omega)⟩, h n (by omega)⟩

theorem reads_le_floor_iff (s : Snapshot) {t : ℝ} {reads : ℕ} (ht : 0 ≤ t) :
    reads ≤ ⌊t / s.pageTime⌋₊ ↔ (reads : ℝ) * s.pageTime ≤ t :=
  (Nat.le_floor_iff (div_nonneg ht s.pageTime_pos.le)).trans (le_div_iff₀ s.pageTime_pos)

theorem bandNeed_le_warm (s : Snapshot) {b : ℕ → ℝ} (hb : s.OptimisticProfile b)
    {i : ℕ} (hi : i < s.count) : s.bandNeed b i ≤ s.warm (i + 1) := by
  have h := (s.reads_le_floor_iff (hb.nonneg (i + 1))).2 (hb.bandwidth i hi)
  unfold bandNeed
  omega

private theorem upper_witness (s : Snapshot) (b : ℕ → ℝ)
    (h : s.upper b s.count < s.warm s.count) :
    ∃ i < s.count, s.capLimit b i = s.upper b s.count := by
  have hu := (s.le_upper_iff b s.count (s.upper b s.count)).1 le_rfl
  by_contra! hn
  have hu' := (s.le_upper_iff b s.count (s.upper b s.count + 1)).2
    ⟨by omega, fun i hi => by have := hn i hi; have := hu.2 i hi; omega⟩
  omega

private theorem conflict_strict (s : Snapshot) {b : ℕ → ℝ} (hb : s.OptimisticProfile b)
    {j : ℕ} (hj : j < s.count) (hConflict : s.upper b s.count < s.bandNeed b j) :
    ((s.pages (j + 1) - (s.upper b s.count + 1) : ℕ) : ℝ) * s.pageTime < b (j + 1) := by
  let U := s.upper b s.count
  have hjWarm := s.bandNeed_le_warm hb hj
  have hUtotal : U < s.warm s.count :=
    (hConflict.trans_le hjWarm).trans_le (s.warm_mono (by omega))
  obtain ⟨p, hp, hCap⟩ := s.upper_witness b hUtotal
  have hpWarm : s.warm (p + 1) ≤ U := by
    simp only [capLimit] at hCap
    omega
  have hpj : p < j := by
    by_contra! h
    have hw := s.warm_mono (show j + 1 ≤ p + 1 by omega)
    omega
  have hP := s.le_maxSlots b (hb.capacity p hp)
  let z := s.maxSlots b p + 1
  have hzFormula : z + s.warm (p + 1) = s.pages (p + 1) + U + 1 := by
    simp only [capLimit] at hCap
    dsimp [z]
    omega
  have hGrowth := s.pages_growth (show p + 1 ≤ j + 1 by omega)
  have hzj : z ≤ s.pages (j + 1) := by omega
  have hShift := capacityFits_shift hzj (hb.capacity j hj)
  obtain ⟨extra, hEvents, hLate⟩ := s.releases_extend_after hb.mono (show p ≤ j by omega)
  have hStrict : b (p + 1) + ((s.pages (j + 1) - z : ℕ) : ℝ) * s.pageTime < b (j + 1) := by
    by_contra! h
    have hDeadline : b (j + 1) - ((s.pages (j + 1) - z : ℕ) : ℝ) * s.pageTime ≤ b (p + 1) := by
      linarith
    have hFit := capacityFits_mono_time hDeadline hShift
    rw [hEvents] at hFit
    exact s.no_capacity_after_maxSlots b p (capacityFits_removeLate s.pageTime_pos hLate hFit)
  have hPages := s.warm_le_pages (p + 1)
  have hUnits : s.pages (j + 1) - (U + 1) =
      (s.pages (p + 1) - s.warm (p + 1)) + (s.pages (j + 1) - z) := by omega
  rw [hUnits, Nat.cast_add, add_mul]
  have hBand := hb.bandwidth p hp
  linarith

/-- Eq. (8) for any profile satisfying the optimistic bounds, with real-valued time. -/
theorem adjacent_of_profile (s : Snapshot) {b : ℕ → ℝ} (hb : s.OptimisticProfile b) :
    s.lower b s.count ≤ s.upper b s.count + 1 := by
  apply (s.lower_le_iff b s.count (s.upper b s.count + 1)).2
  intro j hj
  by_cases h : s.bandNeed b j ≤ s.upper b s.count
  · omega
  · have hs := s.conflict_strict hb hj (Nat.lt_of_not_ge h)
    have hf := (s.reads_le_floor_iff (hb.nonneg (j + 1))).2 hs.le
    unfold bandNeed
    omega

/-- The first statement of Lemma 3, with all bounds computed from the input snapshot. -/
theorem adjacent (s : Snapshot) :
    s.lower s.optimisticTime s.count ≤ s.upper s.optimisticTime s.count + 1 :=
  s.adjacent_of_profile s.optimisticTime_profile

theorem adjacent_aligned_of_profile (s : Snapshot) {b : ℕ → ℝ} (hb : s.OptimisticProfile b)
    (hGrid : ∀ i < s.count, ∃ m : ℕ, b (i + 1) = (m : ℝ) * s.pageTime) :
    s.lower b s.count ≤ s.upper b s.count := by
  apply (s.lower_le_iff b s.count (s.upper b s.count)).2
  intro j hj
  by_contra! h
  have hs := s.conflict_strict hb hj h
  obtain ⟨m, hm⟩ := hGrid j hj
  rw [hm] at hs
  have hmLt : s.pages (j + 1) - (s.upper b s.count + 1) < m := by
    exact_mod_cast (lt_of_mul_lt_mul_right hs s.pageTime_pos.le)
  have hFloor := (s.reads_le_floor_iff (hb.nonneg (j + 1))).2 (le_of_eq hm.symm)
  have hUcap : s.upper b s.count < s.pages (j + 1) := by
    unfold bandNeed at h
    omega
  unfold bandNeed at h
  omega

private theorem releases_on_grid (s : Snapshot) (a : ℕ → ℝ) (i : ℕ)
    (hGrid : ∀ j < i, ∃ k : ℕ, a (j + 1) + (s.job j).hold = (k : ℝ) * s.pageTime) :
    ∀ x ∈ s.releases a i, ∃ k : ℕ, x = (k : ℝ) * s.pageTime := by
  induction i with
  | zero => simp [releases]
  | succ i ih =>
    intro x hx
    rw [releases] at hx
    rcases List.mem_append.mp hx with hPast | hCurrent
    · apply ih (fun j hj => hGrid j (by omega)) x hPast
    · rw [(List.mem_replicate.mp hCurrent).2]
      exact hGrid i (by omega)

private theorem max_on_grid {δ a b : ℝ} (ha : ∃ n : ℕ, a = (n : ℝ) * δ)
    (hb : ∃ n : ℕ, b = (n : ℝ) * δ) : ∃ n : ℕ, max a b = (n : ℝ) * δ := by
  rcases le_total a b with hab | hba
  · simpa [max_eq_right hab] using hb
  · simpa [max_eq_left hba] using ha

theorem optimisticTime_on_grid (s : Snapshot)
    (hReady : ∀ i < s.count, ∃ m : ℕ, (s.job i).ready = (m : ℝ) * s.pageTime)
    (hHold : ∀ i < s.count, ∃ m : ℕ, (s.job i).hold = (m : ℝ) * s.pageTime)
    (k : ℕ) (hk : k ≤ s.count) : ∃ m : ℕ, s.optimisticTime k = (m : ℝ) * s.pageTime := by
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    cases k with
    | zero => exact ⟨0, by simp [optimisticTime, optimisticState]⟩
    | succ i =>
      have hi : i < s.count := by omega
      have hEvents := s.releases_on_grid s.optimisticTime i (by
        intro j hj
        obtain ⟨a, ha⟩ := ih (j + 1) (by omega) (by omega)
        obtain ⟨u, hu⟩ := hHold j (by omega)
        exact ⟨a + u, by rw [ha, hu, Nat.cast_add, add_mul]⟩)
      rw [s.optimisticTime_step, nextOptimistic]
      exact max_on_grid (ih i (by omega) (by omega)) (max_on_grid (hReady i hi)
        (max_on_grid ⟨_, rfl⟩ (capacityTime_grid (s.rank_available s.optimisticTime hi) hEvents)))

/-- The page-clock-aligned part of Lemma 3. -/
theorem adjacent_aligned (s : Snapshot)
    (hReady : ∀ i < s.count, ∃ m : ℕ, (s.job i).ready = (m : ℝ) * s.pageTime)
    (hHold : ∀ i < s.count, ∃ m : ℕ, (s.job i).hold = (m : ℝ) * s.pageTime) :
    s.lower s.optimisticTime s.count ≤ s.upper s.optimisticTime s.count :=
  s.adjacent_aligned_of_profile s.optimisticTime_profile fun i hi =>
    s.optimisticTime_on_grid hReady hHold (i + 1) (by omega)

end Snapshot
end KVCache
