import ComeCloser.GenreControls

namespace ComeCloser

noncomputable def countryResidual (position centroid : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun coordinate => position coordinate - centroid coordinate

noncomputable def reconstructCountryResidual
    (residual centroid : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun coordinate => residual coordinate + centroid coordinate

theorem reconstructExactCountryResidual (position centroid : Fin 3 → ℝ) :
    reconstructCountryResidual (countryResidual position centroid) centroid = position := by
  funext coordinate
  simp [reconstructCountryResidual, countryResidual]

noncomputable def countryNeighborGain (randomMean retrievedMean : ℝ) : ℝ :=
  1 - retrievedMean / randomMean

theorem countryNeighborGainRandom (randomMean : ℝ) (positive : 0 < randomMean) :
    countryNeighborGain randomMean randomMean = 0 := by
  simp [countryNeighborGain, ne_of_gt positive]

theorem countryNeighborGainPositive (randomMean retrievedMean : ℝ)
    (positive : 0 < randomMean) (closer : retrievedMean < randomMean) :
    0 < countryNeighborGain randomMean retrievedMean := by
  unfold countryNeighborGain
  have ratio : retrievedMean / randomMean < 1 := (div_lt_one positive).2 closer
  linarith

noncomputable def equalBlockMean (blockCount : ℕ) (value : Fin blockCount → ℝ) : ℝ :=
  (∑ block, value block) / (blockCount : ℝ)

noncomputable def measuredLayerDecline (peakScore laterScore : ℝ) : ℝ :=
  peakScore - laterScore

def DetectedLayerDecline (peakScore laterScore radius : ℝ) : Prop :=
  0 < measuredLayerDecline peakScore laterScore - radius

theorem detectedDeclineHasPositiveEstimate (peakScore laterScore radius : ℝ)
    (radiusNonnegative : 0 ≤ radius)
    (detected : DetectedLayerDecline peakScore laterScore radius) :
    laterScore < peakScore := by
  unfold DetectedLayerDecline measuredLayerDecline at detected
  linarith

def SustainedDetectedDecline (layerCount runLength start : ℕ)
    (detected : ℕ → Prop) : Prop :=
  start + runLength ≤ layerCount ∧
    ∀ offset < runLength, detected (start + offset)

noncomputable def tieAveragedNeighborDistance
    (strictDistance tiedDistance : ℝ) (strictCount tiedCount neighborCount : ℕ) : ℝ :=
  (strictDistance + tiedDistance *
    (((neighborCount : ℝ) - (strictCount : ℝ)) / (tiedCount : ℝ))) /
      (neighborCount : ℝ)

noncomputable def bootstrapBlockMean (blockCount : ℕ)
    (multiplicity : Fin blockCount → ℕ) (value : Fin blockCount → ℝ) : ℝ :=
  (∑ block, (multiplicity block : ℝ) * value block) / (blockCount : ℝ)

noncomputable def jointCurveDeviation (lastLayer : ℕ)
    (peak : Fin (lastLayer + 1))
    (score resampledScore : Fin (lastLayer + 1) → ℝ) : ℝ :=
  max
    (Finset.univ.sup' Finset.univ_nonempty
      (fun layer => |resampledScore layer - score layer|))
    (Finset.univ.sup' Finset.univ_nonempty
      (fun layer => |(resampledScore peak - resampledScore layer) -
        (score peak - score layer)|))

noncomputable def bonferroniTailProbability (alpha : ℝ) (familyCount : ℕ) : ℝ :=
  alpha / (familyCount : ℝ)

end ComeCloser
