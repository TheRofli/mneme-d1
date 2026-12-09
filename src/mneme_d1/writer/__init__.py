"""Production explanation writer package for `mneme-d1` (format v2, ADR-031 & ADR-034).

Architectural split (Клод Edits #1 and #2, ADR-034):
- Code (`format_v2.py`, `renderer.py`, `validator_v2.py`) performs 100% of logic:
  factor placement (`FOR`/`AGAINST`), ranking, `main_difference` direction,
  measured numeric attribution (`Δp`, `Δlogit`, probabilities), localized `- NONE`
  rendering, and deterministic `NOTE:` section generation (`empty_state_flag`,
  3 `coverage_status` states, `format_unstable`).
- LLM (`elephant-1` + unmerged LoRA) generates ONLY faithful fact paraphrases
  (`DECISION`, `FOR`, `AGAINST`, `WHY <A> NOT <B>`) without `NOTE:` and without
  causal speculation beyond the source `span`.
"""

from mneme_d1.writer.format_v2 import (
    LANG_NAMES,
    SUPPORTED_LANGS,
    build_writer_card_v2,
    build_writer_messages_v2,
)
from mneme_d1.writer.renderer import (
    render_final_explanation,
    render_none_phrase,
    render_note_lines,
)
from mneme_d1.writer.validator_v2 import (
    FORBIDDEN_ALL_CAUSES_PATTERNS,
    has_forbidden_all_causes,
    parse_writer_output_v2,
    validate_writer_output_v2,
)

__all__ = [
    "FORBIDDEN_ALL_CAUSES_PATTERNS",
    "LANG_NAMES",
    "SUPPORTED_LANGS",
    "build_writer_card_v2",
    "build_writer_messages_v2",
    "has_forbidden_all_causes",
    "parse_writer_output_v2",
    "render_final_explanation",
    "render_none_phrase",
    "render_note_lines",
    "validate_writer_output_v2",
]
