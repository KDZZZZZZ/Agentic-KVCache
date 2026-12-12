import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace KVCache

noncomputable section

/-- Each entry is one released slot, so repeated times contribute their multiplicities. -/
def releasedBy (events : List ℝ) (t : ℝ) : ℕ :=
  (events.filter (fun x => decide (x ≤ t))).length

theorem releasedBy_le_length (events : List ℝ) (t : ℝ) :
    releasedBy events t ≤ events.length :=
  List.length_filter_le _ _

theorem releasedBy_mono_time {t t' : ℝ} (ht : t ≤ t') (events : List ℝ) :
    releasedBy events t ≤ releasedBy events t' := by
  induction events with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : x ≤ t
    · have hx' : x ≤ t' := hx.trans ht
      simpa [releasedBy, hx, hx'] using Nat.succ_le_succ ih
    · by_cases hx' : x ≤ t'
      · have h := ih.trans (Nat.le_succ (releasedBy xs t'))
        simpa [releasedBy, hx, hx'] using h
      · simpa [releasedBy, hx, hx'] using ih

@[simp] theorem releasedBy_append (events extra : List ℝ) (t : ℝ) :
    releasedBy (events ++ extra) t = releasedBy events t + releasedBy extra t := by
  simp [releasedBy]

private theorem releasedBy_eq_zero_of_lt {events : List ℝ} {t : ℝ}
    (h : ∀ x ∈ events, t < x) : releasedBy events t = 0 := by
  have hnil : events.filter (fun x => decide (x ≤ t)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro x hx
    simp [not_le.mpr (h x hx)]
  simp [releasedBy, hnil]

/--
Capacity condition from Eq. (4). With zero-based release index h, the
(h + 1)-st slot must be available early enough for z - M - h sequential
reads. Equivalently, enough slots must have been released by its deadline.
-/
def capacityFits (M : ℕ) (δ : ℝ) (events : List ℝ) (z : ℕ) (t : ℝ) : Prop :=
  ∀ h : ℕ, h < z - M →
    h + 1 ≤ releasedBy events (t - ((z - M - h : ℕ) : ℝ) * δ)

theorem capacityFits_zero {M z : ℕ} {δ t : ℝ} {events : List ℝ} (hz : z ≤ M) :
    capacityFits M δ events z t := by
  intro h hh
  omega

theorem capacityFits_bound_slots {M z : ℕ} {δ t : ℝ} {events : List ℝ}
    (hfit : capacityFits M δ events z t) : z ≤ M + events.length := by
  by_cases hz : z ≤ M
  · omega
  have hr := hfit (z - M - 1) (by omega)
  have hl := releasedBy_le_length events (t - ((z - M - (z - M - 1) : ℕ) : ℝ) * δ)
  omega

theorem capacityFits_mono_time {M z : ℕ} {δ t t' : ℝ} {events : List ℝ}
    (ht : t ≤ t') (hfit : capacityFits M δ events z t) :
    capacityFits M δ events z t' := by
  intro h hh
  exact (hfit h hh).trans (releasedBy_mono_time (sub_le_sub_right ht _) events)

theorem capacityFits_mono_events {M z : ℕ} {δ t : ℝ} {events extra : List ℝ}
    (hfit : capacityFits M δ events z t) :
    capacityFits M δ (events ++ extra) z t := by
  intro h hh
  rw [releasedBy_append]
  exact (hfit h hh).trans (Nat.le_add_right _ _)

theorem capacityFits_shift {M z z' : ℕ} {δ t : ℝ} {events : List ℝ}
    (hz : z ≤ z') (hfit : capacityFits M δ events z' t) :
    capacityFits M δ events z (t - ((z' - z : ℕ) : ℝ) * δ) := by
  intro h hh
  have hh' : h < z' - M := by omega
  have hcount : z' - M - h = z - M - h + (z' - z) := by omega
  have heq : t - ((z' - z : ℕ) : ℝ) * δ - ((z - M - h : ℕ) : ℝ) * δ =
      t - ((z' - M - h : ℕ) : ℝ) * δ := by
    rw [hcount, Nat.cast_add, add_mul]
    linarith
  rw [heq]
  exact hfit h hh'

theorem capacityFits_mono_target {M z z' : ℕ} {δ t : ℝ} {events : List ℝ}
    (hδ : 0 ≤ δ) (hz : z ≤ z') (hfit : capacityFits M δ events z' t) :
    capacityFits M δ events z t := by
  apply capacityFits_mono_time _ (capacityFits_shift hz hfit)
  exact sub_le_self _ (mul_nonneg (Nat.cast_nonneg _) hδ)

theorem capacityFits_removeLate {M z : ℕ} {δ t : ℝ} {events extra : List ℝ}
    (hδ : 0 < δ) (hlate : ∀ a ∈ extra, t ≤ a)
    (hfit : capacityFits M δ (events ++ extra) z t) :
    capacityFits M δ events z t := by
  intro h hh
  have hslots : 0 < ((z - M - h : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hcut : t - ((z - M - h : ℕ) : ℝ) * δ < t :=
    sub_lt_self _ (mul_pos hslots hδ)
  have hzero : releasedBy extra (t - ((z - M - h : ℕ) : ℝ) * δ) = 0 :=
    releasedBy_eq_zero_of_lt (fun x hx => hcut.trans_le (hlate x hx))
  simpa only [releasedBy_append, hzero, Nat.add_zero] using hfit h hh

private def orderReleases (events : List ℝ) : List ℝ :=
  events.mergeSort (fun a b => decide (a ≤ b))

private theorem orderReleases_perm (events : List ℝ) :
    (orderReleases events).Perm events :=
  List.mergeSort_perm _ _

private theorem orderReleases_sorted (events : List ℝ) :
    (orderReleases events).Pairwise (· ≤ ·) := by
  unfold orderReleases
  have h := List.pairwise_mergeSort (le := fun (a b : ℝ) => decide (a ≤ b))
    (fun a b c hab hbc => decide_eq_true ((of_decide_eq_true hab).trans (of_decide_eq_true hbc)))
    (fun a b => by simpa using le_total a b) events
  simpa using h

private theorem releasedBy_orderReleases (events : List ℝ) (t : ℝ) :
    releasedBy (orderReleases events) t = releasedBy events t :=
  ((orderReleases_perm events).filter _).length_eq

private theorem releasedBy_cons_of_le {x t : ℝ} {xs : List ℝ} (hx : x ≤ t) :
    releasedBy (x :: xs) t = releasedBy xs t + 1 := by
  simp [releasedBy, hx]

private theorem releasedBy_cons_of_lt {x t : ℝ} {xs : List ℝ}
    (hs : (x :: xs).Pairwise (· ≤ ·)) (hx : t < x) :
    releasedBy (x :: xs) t = 0 := by
  apply releasedBy_eq_zero_of_lt
  intro y hy
  rcases List.mem_cons.mp hy with rfl | hy
  · exact hx
  · exact hx.trans_le ((List.pairwise_cons.mp hs).1 y hy)

private theorem rank_le_iff_releasedBy {events : List ℝ} {t : ℝ}
    (hs : events.Pairwise (· ≤ ·)) (h : ℕ) (hh : h < events.length) :
    events[h] ≤ t ↔ h + 1 ≤ releasedBy events t := by
  induction events generalizing h with
  | nil => simp at hh
  | cons x xs ih =>
    cases h with
    | zero =>
      change x ≤ t ↔ 1 ≤ releasedBy (x :: xs) t
      by_cases hx : x ≤ t
      · rw [releasedBy_cons_of_le hx]
        simp [hx]
      · rw [releasedBy_cons_of_lt hs (lt_of_not_ge hx)]
        simp [hx]
    | succ h =>
      have hh' : h < xs.length := by simpa using hh
      have hs' := (List.pairwise_cons.mp hs).2
      change xs[h] ≤ t ↔ h + 1 + 1 ≤ releasedBy (x :: xs) t
      by_cases hx : x ≤ t
      · rw [releasedBy_cons_of_le hx, ih hs' h hh']
        omega
      · have hhead := (List.pairwise_cons.mp hs).1 xs[h] (List.getElem_mem hh')
        have htail : ¬ xs[h] ≤ t := fun hle => hx (hhead.trans hle)
        rw [releasedBy_cons_of_lt hs (lt_of_not_ge hx)]
        simp [htail]

/-- The finite branch of Eq. (4), with zero included as the initial horizon. -/
def capacityTime (M : ℕ) (δ : ℝ) (events : List ℝ) (z : ℕ) : ℝ :=
  ((List.range (z - M)).map (fun h =>
    (orderReleases events)[h]?.getD 0 + ((z - M - h : ℕ) : ℝ) * δ)).foldr max 0

private theorem foldr_max_le {xs : List ℝ} {t : ℝ} :
    xs.foldr max 0 ≤ t ↔ 0 ≤ t ∧ ∀ x ∈ xs, x ≤ t := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, max_le_iff, and_left_comm]

theorem capacityTime_nonneg (M : ℕ) (δ : ℝ) (events : List ℝ) (z : ℕ) :
    0 ≤ capacityTime M δ events z := by
  exact ((foldr_max_le).mp (le_refl (capacityTime M δ events z))).1

theorem capacityFits_iff_capacityTime_le {M z : ℕ} {δ t : ℝ} {events : List ℝ}
    (hz : z ≤ M + events.length) (ht : 0 ≤ t) :
    capacityFits M δ events z t ↔ capacityTime M δ events z ≤ t := by
  rw [capacityTime, foldr_max_le]
  simp only [ht, true_and, List.forall_mem_map, List.mem_range]
  unfold capacityFits
  apply forall_congr'
  intro h
  apply forall_congr'
  intro hh
  have hlen : (orderReleases events).length = events.length :=
    (orderReleases_perm events).length_eq
  have hrank : h < (orderReleases events).length := by omega
  rw [← releasedBy_orderReleases events, ← rank_le_iff_releasedBy (orderReleases_sorted events) h hrank]
  simp only [List.getElem?_eq_getElem hrank, Option.getD_some]
  exact le_sub_iff_add_le

theorem capacityFits_at_capacityTime {M z : ℕ} {δ : ℝ} {events : List ℝ}
    (hz : z ≤ M + events.length) :
    capacityFits M δ events z (capacityTime M δ events z) :=
  (capacityFits_iff_capacityTime_le hz (capacityTime_nonneg M δ events z)).mpr le_rfl

private theorem foldr_max_grid (δ : ℝ) (xs : List ℝ)
    (hgrid : ∀ x ∈ xs, ∃ n : ℕ, x = (n : ℝ) * δ) :
    ∃ n : ℕ, xs.foldr max 0 = (n : ℝ) * δ := by
  induction xs with
  | nil => exact ⟨0, by simp⟩
  | cons x xs ih =>
    have htail : ∀ y ∈ xs, ∃ n : ℕ, y = (n : ℝ) * δ :=
      fun y hy => hgrid y (List.mem_cons_of_mem x hy)
    simp only [List.foldr_cons]
    rcases le_total x (xs.foldr max 0) with hle | hle
    · rw [max_eq_right hle]
      exact ih htail
    · rw [max_eq_left hle]
      exact hgrid x (by simp)

theorem capacityTime_grid {M z : ℕ} {δ : ℝ} {events : List ℝ}
    (hz : z ≤ M + events.length) (hgrid : ∀ x ∈ events, ∃ n : ℕ, x = (n : ℝ) * δ) :
    ∃ n : ℕ, capacityTime M δ events z = (n : ℝ) * δ := by
  unfold capacityTime
  apply foldr_max_grid
  intro x hx
  obtain ⟨h, hh, rfl⟩ := List.mem_map.mp hx
  have hbound : h < z - M := List.mem_range.mp hh
  have hp := orderReleases_perm events
  have hlen := hp.length_eq
  have hi : h < (orderReleases events).length := by omega
  obtain ⟨n, hn⟩ := hgrid (orderReleases events)[h] (hp.mem_iff.mp (List.getElem_mem hi))
  use n + (z - M - h)
  simp only [List.getElem?_eq_getElem hi, Option.getD_some, hn, Nat.cast_add, add_mul]

/--
Ordered read starts for a prefix with a fixed list of slot release times.
Every in-flight read already occupies a slot at its start.
-/
structure SerialReads (M K q : ℕ) (δ : ℝ) (events : List ℝ) (t : ℝ)
    (start : ℕ → ℝ) : Prop where
  nonneg : ∀ j, j < q → 0 ≤ start j
  finish : ∀ j, j < q → start j + δ ≤ t
  slots : ∀ j, j < q → j + 1 ≤ M - K + releasedBy events (start j)
  consecutive : ∀ j, j + 1 < q → start j + δ ≤ start (j + 1)

private theorem serialReads_spacing {M K q : ℕ} {δ t : ℝ} {events : List ℝ}
    {start : ℕ → ℝ} (hread : SerialReads M K q δ events t start)
    (j m : ℕ) (h : j + m < q) :
    start j + (m : ℝ) * δ ≤ start (j + m) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hstep := hread.consecutive (j + m) (by omega)
    have hprev := ih (by omega)
    change start j + ((m + 1 : ℕ) : ℝ) * δ ≤ start (j + m + 1)
    rw [Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    linarith

/--
Bandwidth together with the capacity term characterizes prefix read
feasibility for fixed release events. In the reverse direction, pack
the q reads consecutively up to the deadline; every required slot
deadline then coincides with a read start.
-/
theorem serialReads_exists_iff {M K q : ℕ} {δ t : ℝ} {events : List ℝ}
    (hK : K ≤ M) (hδ : 0 ≤ δ) (ht : 0 ≤ t) :
    (∃ start, SerialReads M K q δ events t start) ↔
    (q : ℝ) * δ ≤ t ∧ capacityFits M δ events (K + q) t := by
  constructor
  · rintro ⟨start, hread⟩
    constructor
    · by_cases hq : q = 0
      · simpa [hq] using ht
      · have hlast := hread.finish (q - 1) (by omega)
        have hfirst := hread.nonneg 0 (by omega)
        have hgap := serialReads_spacing hread 0 (q - 1) (by omega)
        simp only [Nat.zero_add] at hgap
        have hq' : q = (q - 1) + 1 := by omega
        calc
          (q : ℝ) * δ = (((q - 1 : ℕ) : ℝ) + 1) * δ := by
            exact congrArg (fun n : ℕ => (n : ℝ) * δ) hq' |>.trans (by simp)
          _ ≤ t := by rw [add_mul, one_mul]; linarith
    · intro h hh
      let j := M - K + h
      have hj : j < q := by dsimp [j]; omega
      have hstart := hread.slots j hj
      have hcount : h + 1 ≤ releasedBy events (start j) := by
        dsimp [j] at hstart ⊢
        omega
      have hlast := hread.finish (q - 1) (by omega)
      have hgap := serialReads_spacing hread j (q - 1 - j) (by omega)
      have hindex : j + (q - 1 - j) = q - 1 := by omega
      rw [hindex] at hgap
      have hpages : K + q - M - h = (q - 1 - j) + 1 := by dsimp [j]; omega
      have hcut : start j ≤ t - ((K + q - M - h : ℕ) : ℝ) * δ := by
        rw [hpages, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
        linarith
      exact hcount.trans (releasedBy_mono_time hcut events)
  · rintro ⟨hb, hc⟩
    let start := fun j : ℕ => t - ((q - j : ℕ) : ℝ) * δ
    refine ⟨start, ⟨?_, ?_, ?_, ?_⟩⟩
    · intro j _
      have hjq : ((q - j : ℕ) : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr (Nat.sub_le _ _)
      exact sub_nonneg.mpr ((mul_le_mul_of_nonneg_right hjq hδ).trans hb)
    · intro j hj
      have hjq : (1 : ℝ) ≤ ((q - j : ℕ) : ℝ) := by
        exact_mod_cast (show 1 ≤ q - j by omega)
      have hld := mul_le_mul_of_nonneg_right hjq hδ
      simp only [one_mul] at hld
      dsimp [start]
      linarith
    · intro j hj
      by_cases hfree : j < M - K
      · omega
      · let h := j - (M - K)
        have hh : h < K + q - M := by dsimp [h]; omega
        have hcount := hc h hh
        have hpages : K + q - M - h = q - j := by dsimp [h]; omega
        rw [hpages] at hcount
        dsimp [h] at hcount
        dsimp [start]
        omega
    · intro j hj
      have hpages : q - j = q - (j + 1) + 1 := by omega
      dsimp [start]
      rw [hpages, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
      linarith

theorem serialReads_earliest_iff {M K q : ℕ} {δ t : ℝ} {events : List ℝ}
    (hK : K ≤ M) (hδ : 0 ≤ δ) (ht : 0 ≤ t) (hz : K + q ≤ M + events.length) :
    (∃ start, SerialReads M K q δ events t start) ↔
    max ((q : ℝ) * δ) (capacityTime M δ events (K + q)) ≤ t := by
  rw [serialReads_exists_iff hK hδ ht, capacityFits_iff_capacityTime_le hz ht, max_le_iff]

end

end KVCache
