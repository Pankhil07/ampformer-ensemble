from ampformer_ensemble.targets import (
    APEX_TARGET_ALIASES,
    GRAM_NEGATIVE_TARGETS,
    GRAM_POSITIVE_TARGETS,
    TARGETS,
    canonical_target_name,
)


def test_eleven_targets_split_by_gram_stain():
    assert len(TARGETS) == 11
    assert len(GRAM_NEGATIVE_TARGETS) == 7
    assert len(GRAM_POSITIVE_TARGETS) == 4
    assert GRAM_NEGATIVE_TARGETS + GRAM_POSITIVE_TARGETS == TARGETS


def test_every_alias_names_a_real_target():
    assert set(APEX_TARGET_ALIASES) <= set(TARGETS)


def test_canonical_name_passes_through_unaliased_targets():
    assert canonical_target_name("P. aeruginosa PAO1") == "P. aeruginosa PAO1"
    assert canonical_target_name("E. coli AIC221") == "E. coli AIG221"
