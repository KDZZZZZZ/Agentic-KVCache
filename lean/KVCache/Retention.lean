import Lean

/-!
# Single-cutoff retention

Theorem 1 of the manuscript, with zero-based request and page indices. Each
plan assigns its missing pages to the read intervals of a fixed timeline. The
proof keeps the timeline and the total number of retained pages, and reassigns
the intervals to pages in request order.
-/

namespace KVCache.Retention

/-- Sum over the first `i` requests. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => prefixSum f i + f i

@[simp] theorem prefixSum_zero (f : Nat → Nat) : prefixSum f 0 = 0 := rfl

@[simp] theorem prefixSum_succ (f : Nat → Nat) (i : Nat) :
    prefixSum f (i + 1) = prefixSum f i + f i := rfl

theorem prefixSum_mono (f : Nat → Nat) {i j : Nat} (hij : i ≤ j) :
    prefixSum f i ≤ prefixSum f j := by
  induction j with
  | zero =>
      obtain rfl : i = 0 := by omega
      exact Nat.le_refl _
  | succ j ih =>
      by_cases hi : i ≤ j
      · have := ih hi
        rw [prefixSum_succ]
        omega
      · obtain rfl : i = j + 1 := by omega
        exact Nat.le_refl _

theorem prefixSum_le {f g : Nat → Nat} {i : Nat} (h : ∀ j < i, f j ≤ g j) :
    prefixSum f i ≤ prefixSum g i := by
  induction i with
  | zero => simp
  | succ i ih =>
      have hp := ih (fun j hj => h j (by omega))
      have hn := h i (by omega)
      simp only [prefixSum_succ]
      omega

/-- The retained pages of request `i` according to equation (2). -/
def greedyKeep (warm : Nat → Nat) (K i : Nat) : Nat :=
  min (warm i) (K - prefixSum warm i)

theorem greedyKeep_le (warm : Nat → Nat) (K i : Nat) :
    greedyKeep warm K i ≤ warm i := Nat.min_le_left _ _

/-- The same allocation attains the upper bound on every retained prefix. -/
theorem prefixSum_greedyKeep (warm : Nat → Nat) (K i : Nat) :
    prefixSum (greedyKeep warm K) i = min K (prefixSum warm i) := by
  induction i with
  | zero => simp
  | succ i ih =>
      simp only [prefixSum_succ, ih, greedyKeep]
      simp only [Nat.min_def]
      split <;> split <;> split <;> omega

theorem prefixSum_le_greedyKeep {warm keep : Nat → Nat} {N i : Nat} (hi : i ≤ N)
    (legal : ∀ j < N, keep j ≤ warm j) :
    prefixSum keep i ≤ prefixSum (greedyKeep warm (prefixSum keep N)) i := by
  rw [prefixSum_greedyKeep]
  have hk := prefixSum_mono keep hi
  have hr : prefixSum keep i ≤ prefixSum warm i :=
    prefixSum_le (fun j hj => legal j (by omega))
  omega

/-- Any two partially retained requests under equation (2) have the same index. -/
theorem partial_index_unique (warm : Nat → Nat) (K : Nat) {i j : Nat}
    (hi : 0 < greedyKeep warm K i ∧ greedyKeep warm K i < warm i)
    (hj : 0 < greedyKeep warm K j ∧ greedyKeep warm K j < warm j) : i = j := by
  have boundary (p : Nat)
      (hp : 0 < greedyKeep warm K p ∧ greedyKeep warm K p < warm p) :
      prefixSum warm p < K ∧ K < prefixSum warm (p + 1) := by
    simp only [greedyKeep, prefixSum_succ, Nat.min_def] at hp ⊢
    split at hp <;> omega
  have hbi := boundary i hi
  have hbj := boundary j hj
  by_cases hij : i < j
  · have := prefixSum_mono warm (show i + 1 ≤ j by omega)
    omega
  · by_cases hji : j < i
    · have := prefixSum_mono warm (show j + 1 ≤ i by omega)
      omega
    · omega

/-- Number of missing pages for the first `i` requests. -/
def missingPrefix (need keep : Nat → Nat) (i : Nat) : Nat :=
  prefixSum need i - prefixSum keep i

/-- Label of page `page` in request `i` among missing pages in request order. -/
def missingOrdinal (need keep : Nat → Nat) (i page : Nat) : Nat :=
  missingPrefix need keep i + (page - keep i)

theorem missingPrefix_succ {need keep : Nat → Nat} {i : Nat}
    (legal : ∀ j < i + 1, keep j ≤ need j) :
    missingPrefix need keep (i + 1) = missingPrefix need keep i + (need i - keep i) := by
  have hp : prefixSum keep i ≤ prefixSum need i :=
    prefixSum_le (fun j hj => legal j (by omega))
  have hn := legal i (by omega)
  simp only [missingPrefix, prefixSum_succ]
  omega

/-- A missing page of request `i` has an ordinal in that request's block. -/
theorem missingOrdinal_block {need keep : Nat → Nat} {i page : Nat}
    (legal : ∀ j < i + 1, keep j ≤ need j) (hkeep : keep i ≤ page) (hpage : page < need i) :
    missingPrefix need keep i ≤ missingOrdinal need keep i page ∧
      missingOrdinal need keep i page < missingPrefix need keep (i + 1) := by
  rw [missingPrefix_succ legal]
  unfold missingOrdinal
  omega

/-- Every ordinal below the prefix's read count labels an actual missing page. -/
theorem missingOrdinal_exists {need keep : Nat → Nat} {i rank : Nat}
    (legal : ∀ j < i, keep j ≤ need j) (h : rank < missingPrefix need keep i) :
    ∃ j < i, ∃ page, keep j ≤ page ∧ page < need j ∧ missingOrdinal need keep j page = rank := by
  induction i with
  | zero => simp [missingPrefix] at h
  | succ i ih =>
      by_cases hr : rank < missingPrefix need keep i
      · obtain ⟨j, hj, page, hk, hn, hRank⟩ := ih (fun j hj => legal j (by omega)) hr
        exact ⟨j, by omega, page, hk, hn, hRank⟩
      · rw [missingPrefix_succ legal] at h
        refine ⟨i, by omega, keep i + (rank - missingPrefix need keep i), by omega, by omega, ?_⟩
        unfold missingOrdinal
        omega

theorem missingPrefix_mono {need keep : Nat → Nat} {i j : Nat}
    (hij : i ≤ j) (legal : ∀ k < j, keep k ≤ need k) :
    missingPrefix need keep i ≤ missingPrefix need keep j := by
  induction j with
  | zero =>
      obtain rfl : i = 0 := by omega
      exact Nat.le_refl _
  | succ j ih =>
      by_cases hi : i ≤ j
      · have := ih hi (fun k hk => legal k (by omega))
        rw [missingPrefix_succ legal]
        omega
      · obtain rfl : i = j + 1 := by omega
        exact Nat.le_refl _

theorem missingOrdinal_strict_request_order {need keep : Nat → Nat} {i j p q : Nat}
    (hij : i < j) (legal : ∀ k < j + 1, keep k ≤ need k)
    (hpi : keep i ≤ p) (hpn : p < need i) (hqj : keep j ≤ q) (hqn : q < need j) :
    missingOrdinal need keep i p < missingOrdinal need keep j q := by
  have hi := (missingOrdinal_block (fun k hk => legal k (by omega)) hpi hpn).2
  have hj := (missingOrdinal_block legal hqj hqn).1
  have hmid := missingPrefix_mono (show i + 1 ≤ j by omega) (fun k hk => legal k (by omega))
  omega

/-- Together with `missingOrdinal_exists`, the labels are a bijection between
the actual missing suffix pages and the range of chronological read indices. -/
theorem missingOrdinal_unique {need keep : Nat → Nat} {N i j p q : Nat}
    (legal : ∀ k < N, keep k ≤ need k) (hi : i < N) (hj : j < N)
    (hpi : keep i ≤ p) (hpn : p < need i) (hqj : keep j ≤ q) (hqn : q < need j)
    (same : missingOrdinal need keep i p = missingOrdinal need keep j q) :
    i = j ∧ p = q := by
  have hi_eq_j : i = j := by
    by_cases hij : i < j
    · have := missingOrdinal_strict_request_order hij (fun k hk => legal k (by omega))
        hpi hpn hqj hqn
      omega
    · by_cases hji : j < i
      · have := missingOrdinal_strict_request_order hji (fun k hk => legal k (by omega))
          hqj hqn hpi hpn
        omega
      · omega
  subst j
  unfold missingOrdinal at same
  exact ⟨rfl, by omega⟩

/-- Fixed recovery and release times, and unchanged chronological read intervals. -/
structure Timeline (Time : Type) where
  readCount : Nat
  start : Nat → Time
  finish : Nat → Time
  recover : Nat → Time
  release : Nat → Time

/-- The model's occupied slots, including reads in flight. -/
noncomputable def occupancy {Time : Type} [LE Time] (t : Timeline Time)
    (need keep : Nat → Nat) (N : Nat) (now : Time) : Nat := by
  classical
  exact prefixSum keep N + ((List.range t.readCount).filter (fun s => decide (t.start s ≤ now))).length -
    (((List.range N).filter (fun i => decide (t.release i ≤ now))).map need).sum

/-- `slotOf` sends the ordinal of each missing page to its actual read interval.
Distinct pages use distinct intervals and their counts agree. -/
structure FeasibleAssignment {Time : Type} [LE Time] (t : Timeline Time)
    (need keep : Nat → Nat) (N M : Nat) (slotOf : Nat → Nat) : Prop where
  readCount_eq : t.readCount = missingPrefix need keep N
  slot_bound : ∀ rank < t.readCount, slotOf rank < t.readCount
  slot_injective : ∀ a b, a < t.readCount → b < t.readCount → slotOf a = slotOf b → a = b
  ready : ∀ i < N, ∀ page, keep i ≤ page → page < need i →
    t.finish (slotOf (missingOrdinal need keep i page)) ≤ t.recover i
  capacity : ∀ now, occupancy t need keep N now ≤ M

private theorem prefix_card_le (f : Nat → Nat) (n m : Nat)
    (hf : ∀ i < n, f i < m)
    (hinj : ∀ a b, a < n → b < n → f a = f b → a = b) : n ≤ m := by
  have nodup : ((List.range n).map f).Nodup := by
    rw [List.Nodup, List.pairwise_map]
    refine (List.nodup_range (n := n)).imp_of_mem ?_
    intro a b ha hb hab hEq
    exact hab (hinj a b (List.mem_range.mp ha) (List.mem_range.mp hb) hEq)
  have sub : (List.range n).map f ⊆ List.range m := by
    intro v hv
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hv
    exact List.mem_range.mpr (hf a (List.mem_range.mp ha))
  simpa using nodup.length_le_of_subset sub

/-- If `q` distinct original intervals finish by a deadline, so do the first `q`. -/
private theorem chronological_prefix_ready {Time : Type} [LE Time] [Std.IsPreorder Time]
    (t : Timeline Time) (slotOf : Nat → Nat) (q : Nat) (d : Time)
    (ordered : ∀ i j, i ≤ j → j < t.readCount → t.finish i ≤ t.finish j)
    (bound : ∀ rank < q, slotOf rank < t.readCount)
    (inj : ∀ a b, a < q → b < q → slotOf a = slotOf b → a = b)
    (ready : ∀ rank < q, t.finish (slotOf rank) ≤ d) :
    ∀ rank < q, t.finish rank ≤ d := by
  intro rank hRank
  classical
  by_cases hLate : t.finish rank ≤ d
  · exact hLate
  exfalso
  have earlier : ∀ p < q, slotOf p < rank := by
    intro p hp
    by_cases hpr : rank ≤ slotOf p
    · exact False.elim (hLate (Std.le_trans (ordered _ _ hpr (bound p hp)) (ready p hp)))
    · omega
  have := prefix_card_le slotOf q rank earlier inj
  omega

/-- Theorem 1 for the fixed read timeline. The resulting assignment is the
identity on missing-page ordinals, so the original read intervals are used in
request order and pages within each missing suffix are read in increasing order. -/
theorem singleCutoff_reassign {Time : Type} [LE Time] [Std.IsPreorder Time]
    (t : Timeline Time) (need warm keep : Nat → Nat) (N M : Nat) (slotOf : Nat → Nat)
    (legalKeep : ∀ i < N, keep i ≤ warm i) (legalWarm : ∀ i < N, warm i ≤ need i)
    (readOrder : ∀ i j, i ≤ j → j < t.readCount → t.finish i ≤ t.finish j)
    (recoveryOrder : ∀ i j, i ≤ j → j < N → t.recover i ≤ t.recover j)
    (original : FeasibleAssignment t need keep N M slotOf) :
    let K := prefixSum keep N
    let kept := greedyKeep warm K
    (∀ i < N, kept i ≤ warm i) ∧ prefixSum kept N = K ∧
      FeasibleAssignment t need kept N M id ∧
      (∀ i j, 0 < kept i → kept i < warm i → 0 < kept j → kept j < warm j → i = j) := by
  dsimp only
  let K := prefixSum keep N
  let kept := greedyKeep warm K
  change (∀ i < N, kept i ≤ warm i) ∧ prefixSum kept N = K ∧
    FeasibleAssignment t need kept N M id ∧
    (∀ i j, 0 < kept i → kept i < warm i → 0 < kept j → kept j < warm j → i = j)
  have oldLegal : ∀ i < N, keep i ≤ need i := fun i hi =>
    Nat.le_trans (legalKeep i hi) (legalWarm i hi)
  have newLegal : ∀ i < N, kept i ≤ need i := fun i hi =>
    Nat.le_trans (greedyKeep_le warm K i) (legalWarm i hi)
  have hTotal : prefixSum kept N = K := by
    rw [prefixSum_greedyKeep]
    exact Nat.min_eq_left (prefixSum_le legalKeep)
  refine ⟨fun i _ => greedyKeep_le warm K i, hTotal, ?_, ?_⟩
  · refine ⟨?_, fun _ h => h, fun _ _ _ _ eq => eq, ?_, ?_⟩
    · rw [original.readCount_eq]
      simp [missingPrefix, hTotal, K]
    · intro i hi page hk hp
      have hNew := (missingOrdinal_block (fun j hj => newLegal j (by omega)) hk hp).2
      have hDominates := prefixSum_le_greedyKeep (show i + 1 ≤ N by omega) legalKeep
      change prefixSum keep (i + 1) ≤ prefixSum kept (i + 1) at hDominates
      have hMissing : missingPrefix need kept (i + 1) ≤ missingPrefix need keep (i + 1) := by
        unfold missingPrefix
        omega
      have hOld : missingPrefix need keep (i + 1) ≤ t.readCount := by
        rw [original.readCount_eq]
        exact missingPrefix_mono (by omega) oldLegal
      apply chronological_prefix_ready t slotOf (missingPrefix need keep (i + 1)) (t.recover i)
          readOrder (fun rank hr => original.slot_bound rank (by omega))
          (fun a b ha hb => original.slot_injective a b (by omega) (by omega))
      · intro rank hr
        obtain ⟨j, hj, p, hjk, hjn, hOrdinal⟩ :=
          missingOrdinal_exists (fun j hj => oldLegal j (by omega)) hr
        rw [← hOrdinal]
        exact Std.le_trans (original.ready j (by omega) p hjk hjn) (recoveryOrder j i (by omega) hi)
      · exact Nat.lt_of_lt_of_le hNew hMissing
    · intro now
      unfold occupancy
      rw [hTotal]
      exact original.capacity now
  · intro i j hi₁ hi₂ hj₁ hj₂
    exact partial_index_unique warm K ⟨hi₁, hi₂⟩ ⟨hj₁, hj₂⟩

end KVCache.Retention
