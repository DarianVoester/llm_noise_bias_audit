"""Pre-built statistical presets with plain-English explanations.

Each preset points to a module in :mod:`llm_noise_bias_audit.analyses` that defines
``evaluate(df_results, ground_truth=None) -> dict``. Run one with
:func:`llm_noise_bias_audit.analysis.run_analysis`.

Return contract (all keys optional except summary_metrics):
    {"summary_metrics": {...}, "per_model_table": DataFrame, "tables": {name: DataFrame},
     "figures": [plotly figures], "warnings": [str], "interpretation": [str]}
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from llm_noise_bias_audit.analyses import _helpers as helpers_module
from llm_noise_bias_audit.analyses import categorical, effect, mpd, mse, noise_audit, ranking
from llm_noise_bias_audit.schemas import SchemaType

S = SchemaType


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    compatible_schemas: tuple[SchemaType, ...]
    caveat_schemas: tuple[SchemaType, ...]
    plain_english_summary: str
    kahneman_concept: str
    how_to_interpret: str
    module: ModuleType
    min_n: int = 2
    requires_ground_truth: bool = False
    requires_cases: int = 1

    @property
    def evaluate(self) -> Callable[..., dict[str, Any]]:
        """The analysis function ``evaluate(df_results, ground_truth=None) -> dict``."""
        return self.module.evaluate

    @property
    def code(self) -> str:
        """Source code of the analysis (shared helpers first), for reading only."""
        return inspect.getsource(helpers_module) + "\n\n" + inspect.getsource(self.module)

    def compatibility(self, schema: SchemaType) -> str:
        """'recommended', 'caveat' or 'incompatible'."""
        if schema in self.compatible_schemas:
            return "recommended"
        if schema in self.caveat_schemas:
            return "caveat"
        return "incompatible"



# =============================================================================
# 1. Kahneman MSE decomposition
# =============================================================================

PRESET_MSE = Preset(
    id="mse_decomposition",
    name="Kahneman MSE noise decomposition (needs ground truth)",
    compatible_schemas=(S.PERCENTAGE, S.FLOAT, S.LIKERT, S.BOOLEAN, S.CONFIDENCE),
    caveat_schemas=(),
    plain_english_summary=(
        "Compares the answers with the correct value and splits the total error into two "
        "parts: a consistent skew in one direction (bias) and random scatter (noise)."
    ),
    kahneman_concept=(
        "The book's 'error equation': Mean Squared Error = Bias² + Noise². A key insight of "
        "'Noise' is that both parts hurt equally - reducing scatter improves accuracy exactly "
        "as much as reducing an equal amount of bias, even if you don't know the direction "
        "of the bias."
    ),
    how_to_interpret=(
        "- **Bias** = average answer − truth. Positive = systematically too high.\n"
        "- **Noise** = standard deviation across repetitions (how much the answers "
        "scatter for the same case).\n"
        "- **MSE / RMSE** = total error. RMSE is in the units of the answer (e.g. percentage "
        "points).\n"
        "- **Noise share** close to 1 → the model is roughly right on average but unreliable; "
        "close to 0 → reliable but consistently wrong.\n"
        "- For Boolean answers, truth should be 0 or 1 (or a probability)."
    ),
    module=mse,
    min_n=2,
    requires_ground_truth=True,
)


# =============================================================================
# 2. Mean pairwise distance & RMS noise
# =============================================================================

PRESET_MPD = Preset(
    id="mpd_rms_noise",
    name="Mean pairwise distance & RMS noise (no ground truth needed)",
    compatible_schemas=(S.PERCENTAGE, S.FLOAT, S.LIKERT, S.BOOLEAN, S.CONFIDENCE),
    caveat_schemas=(),
    plain_english_summary=(
        "Measures how much the answers disagree with each other - without needing to know "
        "the right answer. If you asked the same model the same question twice, how far apart "
        "would the two answers typically be?"
    ),
    kahneman_concept=(
        "The 'noise audit': in the book, an insurance company asked underwriters to price the "
        "same cases and found a median difference of 55 % between two random underwriters, "
        "while executives expected about 10 %. Noise can be measured without knowing the truth "
        "- disagreement alone proves error exists."
    ),
    how_to_interpret=(
        "- **Mean pairwise distance (MPD)** = average absolute difference between two random "
        "answers of the same model for the same case. 0 = all repetitions agreed exactly.\n"
        "- **RMS noise (SD)** = typical scatter around the model's own average.\n"
        "- **% of scale**: for percentages, RMS noise of 2 = 2 % of the scale. Rule of thumb: "
        "< 5 % small, 5–15 % noticeable, > 15 % severe instability.\n"
        "- **Inter-model MPD** = how much different models disagree on average. If this is "
        "much bigger than intra-model MPD, the choice of model matters more than chance."
    ),
    module=mpd,
)


# =============================================================================
# 3. Noise audit: Level / Stable pattern / Occasion noise
# =============================================================================

PRESET_NOISE_AUDIT = Preset(
    id="noise_audit",
    name="Noise audit: level vs. pattern vs. occasion noise",
    compatible_schemas=(S.PERCENTAGE, S.FLOAT, S.LIKERT, S.CONFIDENCE),
    caveat_schemas=(S.BOOLEAN,),
    plain_english_summary=(
        "Finds out WHY the answers disagree: is one model simply always harsher than another, "
        "does each model have its own quirks on specific cases, or is it just random wobble?"
    ),
    kahneman_concept=(
        "The book splits 'system noise' into three parts: level noise (some judges are "
        "generally more severe), stable pattern noise (a judge reacts idiosyncratically to "
        "particular cases) and occasion noise (the same judge decides differently on another "
        "occasion). Here, judges are models (or model + persona) and cases are your prompts."
    ),
    how_to_interpret=(
        "- **Level noise** high → models differ in their general level (one is always "
        "stricter). A simple calibration offset could fix much of this.\n"
        "- **Stable pattern noise** high → models treat specific cases differently; hard to "
        "fix, and often the largest part in the book's studies.\n"
        "- **Occasion noise** high → the same model gives different answers to the identical "
        "prompt. Lower the temperature or average several answers.\n"
        "- Needs ≥ 2 cases and ≥ 2 judges, and at least 2 answers per model and question: "
        "with a single answer, occasion noise cannot be measured and counts as pattern noise.\n"
        "- Dependable from about 5 judges (models, or model + persona). With 2 or 3, level "
        "noise in particular is very uncertain.\n"
        "- A part estimated below zero is shown as 0, with a warning: it cannot be told apart "
        "from zero.\n"
        "- With Boolean answers it works on proportions and is only approximate."
    ),
    module=noise_audit,
    requires_cases=2,
)


# =============================================================================
# 4. Categorical stability
# =============================================================================

PRESET_CATEGORICAL = Preset(
    id="categorical_stability",
    name="Categorical stability (flip rate & Shannon entropy)",
    compatible_schemas=(S.BOOLEAN, S.ENUM),
    caveat_schemas=(S.LIKERT,),
    plain_english_summary=(
        "For yes/no or pick-a-category questions: how often does the model change its mind "
        "when you ask it the same thing in separate, fresh conversations?"
    ),
    kahneman_concept=(
        "Occasion noise for categorical decisions - like the book's examples of judges or "
        "doctors who reach a different verdict on an identical case depending on the day. "
        "For a yes/no decision, any disagreement means some decisions are simply wrong."
    ),
    how_to_interpret=(
        "- **Mode agreement** = share of repetitions giving the most common answer. 100 % = rock "
        "solid.\n"
        "- **Flip rate** = 1 − mode agreement: how often the model deviates from its own usual "
        "answer. 0 % = always the same; for two options, 50 % = a coin flip.\n"
        "- **Pairwise disagreement** = chance that two random repetitions disagree.\n"
        "- **Normalised entropy**: 0 = complete agreement, 1 = answers spread evenly across "
        "the observed categories (pure randomness)."
    ),
    module=categorical,
)


# =============================================================================
# 5. Anchoring / framing effect size
# =============================================================================



PRESET_EFFECT = Preset(
    id="anchoring_framing_effect",
    name="Anchoring & framing effect size (Mann-Whitney U, Cohen's d, Fisher)",
    compatible_schemas=(S.PERCENTAGE, S.FLOAT, S.LIKERT, S.BOOLEAN, S.CONFIDENCE, S.ENUM),
    caveat_schemas=(),
    plain_english_summary=(
        "Compares two groups of repetitions - e.g. with vs. without an irrelevant number, "
        "or 'gain' vs. 'loss' wording - and measures how strongly that irrelevant change "
        "shifted the answers."
    ),
    kahneman_concept=(
        "Anchoring and framing are classic biases from Kahneman's research: an irrelevant "
        "number pulls estimates towards it, and logically equivalent wording ('90 % survive' "
        "vs. '10 % die') changes decisions. In 'Noise', such irrelevant context effects are a "
        "major source of occasion and pattern noise."
    ),
    how_to_interpret=(
        "- **Shift** = mean of group B − mean of group A, in answer units.\n"
        "- **Cohen's d**: |d| ≈ 0.2 small, 0.5 medium, ≥ 0.8 large effect.\n"
        "- **p-value** (Mann-Whitney U / Fisher / chi-square): below 0.05 means the difference "
        "is unlikely to be pure chance. Corrected for testing several models (Bonferroni).\n"
        "- **Risk difference** (Boolean): change in the share of 'True' answers, e.g. 0.30 = "
        "30 percentage points more 'True' in group B.\n"
        "- **Cramér's V** (categories): 0 = no association, ≥ 0.3 = substantial.\n"
        "- A large effect with a non-significant p-value usually means: collect more repetitions."
    ),
    module=effect,
    min_n=4,
)


# =============================================================================
# 6. Ranking stability
# =============================================================================


PRESET_RANKING = Preset(
    id="ranking_stability",
    name="Ranking stability (Kendall's tau distance & Kendall's W)",
    compatible_schemas=(S.RANKING,),
    caveat_schemas=(),
    plain_english_summary=(
        "For ranking tasks: does the model put the items in the same order every time, or does "
        "it reshuffle its priorities when the context or the chunk order changes?"
    ),
    kahneman_concept=(
        "Pattern noise in rankings - comparable to the book's hiring and performance-rating "
        "examples, where evaluators order the same candidates differently. The book recommends "
        "relative judgments and structured comparisons partly because they reduce such noise."
    ),
    how_to_interpret=(
        "- **Mean Kendall tau distance** = share of item pairs that two random repetitions order "
        "differently. 0 = identical rankings every time, 0.5 = as different as random "
        "orderings, 1 = completely reversed.\n"
        "- **Kendall's W** = overall agreement among all repetitions: 1 = perfect agreement, "
        "0 = no agreement. Above 0.7 is usually considered strong.\n"
        "- **Identical to modal ranking** = share of repetitions that produced exactly the most "
        "common ranking."
    ),
    module=ranking,
)

# =============================================================================
# Registry
# =============================================================================
PRESETS: list[Preset] = [
    PRESET_MSE,
    PRESET_MPD,
    PRESET_NOISE_AUDIT,
    PRESET_CATEGORICAL,
    PRESET_EFFECT,
    PRESET_RANKING,
]
PRESETS_BY_ID: dict[str, Preset] = {p.id: p for p in PRESETS}


def presets_for_schema(schema: SchemaType) -> list[tuple[Preset, str]]:
    """All presets with their compatibility: recommended first, incompatible last."""
    order = {"recommended": 0, "caveat": 1, "incompatible": 2}
    pairs = [(p, p.compatibility(schema)) for p in PRESETS]
    return sorted(pairs, key=lambda pc: order[pc[1]])


def compatibility_matrix() -> list[dict[str, str]]:
    """Schema x preset matrix for documentation and the UI."""
    symbol = {"recommended": "yes", "caveat": "roughly", "incompatible": "-"}
    return [{"schema": s.value, **{p.id: symbol[p.compatibility(s)] for p in PRESETS}}
            for s in SchemaType]

