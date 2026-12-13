import ComeCloser.LocationExperiment

namespace ComeCloser

noncomputable def overlapChanceBaseline (neighborCount candidateCount : ℕ) : ℝ :=
  (neighborCount : ℝ) / (candidateCount : ℝ)

noncomputable def chanceAdjustedOverlap (overlap : ℝ)
    (neighborCount candidateCount : ℕ) : ℝ :=
  (overlap - overlapChanceBaseline neighborCount candidateCount) /
    (1 - overlapChanceBaseline neighborCount candidateCount)

noncomputable def geographicRetrievalSkill
    (randomMean retrievedMean oracleMean : ℝ) : ℝ :=
  (randomMean - retrievedMean) / (randomMean - oracleMean)

end ComeCloser
