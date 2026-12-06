"""Normal-clear classification must distinguish a stage from a full campaign."""

from tools.rl.v912_normal_campaign import cleared


def status(**changes):
    fields = {"cleared": 1, "stage": 7, "supervisor": 9, "practice": 0, "retries": 0}
    fields.update(changes)
    return fields


def test_first_stage_transition_is_not_normal_clear():
    assert not cleared(status(cleared=0, stage=1, supervisor=2), [0, 1])


def test_requires_native_clear_and_ending():
    path = [0, 1, 2, 4, 5, 7]
    assert not cleared(status(cleared=0), path)
    assert not cleared(status(supervisor=2), path)
    assert not cleared(status(stage=5), path)


def test_rejects_practice_continues_and_missing_stage_history():
    path = [0, 1, 2, 4, 5, 7]
    assert not cleared(status(practice=1), path)
    assert not cleared(status(retries=1), path)
    assert not cleared(status(), [7])
    assert not cleared(status(), [0, 1, 4, 5, 7])


def test_accepts_both_natural_main_routes_with_native_clear():
    assert cleared(status(stage=6), [0, 1, 2, 3, 5, 6])
    assert cleared(status(), [0, 1, 2, 4, 5, 7])


def test_extra_does_not_count_as_normal():
    assert not cleared(status(stage=8), [0, 1, 2, 4, 5, 8])
