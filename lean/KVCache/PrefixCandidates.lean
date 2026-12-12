import KVCache.Endpoints

/-! The shared capacity endpoint of §5.3, before committing to a next request. -/

namespace KVCache.Snapshot

/-- Eq. (12)'s capacity ceiling, without the total warm-page bound. -/
noncomputable def capacityCeiling (s : Snapshot) : ℕ → ℕ
  | 0 => s.memory
  | i + 1 => min (s.capacityCeiling i) (s.capLimit s.optimisticTime i)

theorem upper_eq_min_ceiling (s : Snapshot) (i : ℕ) :
    s.upper s.optimisticTime i = min (s.warm s.count) (s.capacityCeiling i) := by
  induction i with
  | zero =>
    simpa [upper, capacityCeiling] using
      (min_eq_left (show s.warm s.count ≤ s.memory from s.initially_fits)).symm
  | succ i ih => simp only [upper, capacityCeiling, ih, min_assoc]

private theorem prefixData_agree (s t : Snapshot) (i : ℕ)
    (hm : s.memory = t.memory) (hδ : s.pageTime = t.pageTime)
    (hj : ∀ j < i, s.job j = t.job j) :
    s.pages i = t.pages i ∧ s.warm i = t.warm i ∧
      s.optimisticTime i = t.optimisticTime i ∧
      s.releases s.optimisticTime i = t.releases t.optimisticTime i := by
  induction i with
  | zero => exact ⟨rfl, rfl, rfl, rfl⟩
  | succ i ih =>
    obtain ⟨hp, hr, hb, he⟩ := ih (fun j hj' => hj j (by omega))
    have hLast := hj i (by omega)
    have hp' : s.pages (i + 1) = t.pages (i + 1) := by
      change s.pages i + (s.job i).pages = t.pages i + (t.job i).pages
      rw [hp, hLast]
    have hr' : s.warm (i + 1) = t.warm (i + 1) := by
      change s.warm i + (s.job i).resident = t.warm i + (t.job i).resident
      rw [hr, hLast]
    have hb' : s.optimisticTime (i + 1) = t.optimisticTime (i + 1) := by
      simp only [optimisticTime_step, nextOptimistic, hb, hLast, hp', hr', he, hm, hδ]
    exact ⟨hp', hr', hb', by simp only [releases, he, hLast, hb']⟩

/-- The prefix statistics in Eq. (12) are independent of the next request. -/
theorem candidate_prefix_agrees (s t : Snapshot) (p : ℕ)
    (hm : s.memory = t.memory) (hδ : s.pageTime = t.pageTime)
    (hj : ∀ j < p, s.job j = t.job j) :
    s.lower s.optimisticTime p = t.lower t.optimisticTime p ∧
      s.capacityCeiling p = t.capacityCeiling p := by
  induction p with
  | zero => exact ⟨rfl, hm⟩
  | succ i ih =>
    have hjPrev : ∀ j < i, s.job j = t.job j := fun j h => hj j (by omega)
    obtain ⟨hL, hC⟩ := ih hjPrev
    obtain ⟨hp, hr, hb, _⟩ := s.prefixData_agree t (i + 1) hm hδ hj
    obtain ⟨_, _, _, he⟩ := s.prefixData_agree t i hm hδ hjPrev
    have hZ : s.maxSlots s.optimisticTime i = t.maxSlots t.optimisticTime i := by
      apply Nat.le_antisymm
      · have hFit := s.maxSlots_fits s.optimisticTime i
        rw [hm, hδ, he, hb] at hFit
        exact t.le_maxSlots t.optimisticTime hFit
      · have hFit := t.maxSlots_fits t.optimisticTime i
        rw [← hm, ← hδ, ← he, ← hb] at hFit
        exact s.le_maxSlots s.optimisticTime hFit
    refine ⟨?_, ?_⟩
    · simp only [lower, bandNeed, hL, hp, hb, hδ]
    · simp only [capacityCeiling, capLimit, hC, hr, hp, hZ]

/-- For an extension by one request, feasibility of the optimistic vector is
decided by comparing its lower endpoint to the shared old capacity ceiling. -/
theorem candidate_endpoint_split (s : Snapshot) (p : ℕ) (hCount : s.count = p + 1) :
    let L := s.lower s.optimisticTime s.count
    let U := s.upper s.optimisticTime s.count
    let C := s.capacityCeiling p
    (L ≤ C ∧ L ≤ U) ∨ (C < L ∧ U = C ∧ L = C + 1) := by
  dsimp only
  let L := s.lower s.optimisticTime s.count
  let U := s.upper s.optimisticTime s.count
  let C := s.capacityCeiling p
  change (L ≤ C ∧ L ≤ U) ∨ (C < L ∧ U = C ∧ L = C + 1)
  have hWarm : L ≤ s.warm s.count := by
    apply (s.lower_le_iff s.optimisticTime s.count (s.warm s.count)).2
    intro i hi
    exact (s.bandNeed_le_warm s.optimisticTime_profile hi).trans (s.warm_mono (by omega))
  have hCap : s.warm s.count ≤ s.capLimit s.optimisticTime p := by
    rw [hCount, capLimit]
    omega
  have hU : U = min (s.warm s.count) C := by
    change s.upper s.optimisticTime s.count = _
    rw [s.upper_eq_min_ceiling]
    have hCeiling : s.capacityCeiling s.count = min C (s.capLimit s.optimisticTime p) := by
      rw [hCount, capacityCeiling]
    rw [hCeiling]
    calc
      _ = min (min (s.warm s.count) (s.capLimit s.optimisticTime p)) C := by ac_rfl
      _ = _ := by rw [min_eq_left hCap]
  by_cases hLC : L ≤ C
  · exact Or.inl ⟨hLC, by rw [hU]; exact le_min hWarm hLC⟩
  · have hCW : C ≤ s.warm s.count := by omega
    have hUC : U = C := hU.trans (min_eq_right hCW)
    have hAdjacent := s.adjacent
    change L ≤ U + 1 at hAdjacent
    exact Or.inr ⟨by omega, hUC, by omega⟩

/-- The optimistic vector attains both objectives in the first branch.
In the crossed branch, the same two retention totals suffice for minimizing
the last recovery time and for minimizing total waiting, independently. -/
theorem candidate_dominance (s : Snapshot) (p : ℕ) (hCount : s.count = p + 1) :
    let L := s.lower s.optimisticTime s.count
    let U := s.upper s.optimisticTime s.count
    let C := s.capacityCeiling p
    (L ≤ C ∧ s.PrefixFeasible U s.optimisticTime ∧
      ∀ K a, s.PrefixFeasible K a → ∀ i ≤ s.count, s.optimisticTime i ≤ a i) ∨
    (L = C + 1 ∧ ∀ K a, s.PrefixFeasible K a →
      ∃ E, (E = C ∨ E = C + 1) ∧ s.PrefixFeasible E (s.recoveryTime E) ∧
        ∀ i ≤ s.count, s.recoveryTime E i ≤ a i) := by
  let L := s.lower s.optimisticTime s.count
  let U := s.upper s.optimisticTime s.count
  let C := s.capacityCeiling p
  rcases s.candidate_endpoint_split p hCount with ⟨hle, hLU⟩ | ⟨hCL, hU, hL⟩
  · exact Or.inl ⟨hle, (s.prefixFeasible_optimistic_iff U).2 ⟨hLU, le_rfl⟩,
      fun _ _ ha => s.optimisticTime_le_of_prefixFeasible ha⟩
  · refine Or.inr ⟨hL, ?_⟩
    intro K a ha
    obtain ⟨E, v, hE, hv, hEarlier⟩ := s.endpoint_dominates ha
    change C < L at hCL
    change U = C at hU
    change L = C + 1 at hL
    change (if L ≤ U then E = U else E = U ∨ E = L) at hE
    have hLU : ¬L ≤ U := by omega
    rw [ite_eq_right hLU, hU, hL] at hE
    exact ⟨E, hE, s.recoveryTime_prefixFeasible (s.reservationFeasible_of_prefixFeasible hv),
      fun i hi => (s.recoveryTime_le_of_prefixFeasible hv i hi).trans (hEarlier i hi)⟩

end KVCache.Snapshot
