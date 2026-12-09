import pytest

NEEDS_RUN_ARTEFACTS = {'test_score_p7_all_pass_and_deterministic', 'test_generated_data_raw_e2_dev_matches_manifest', 'test_generated_data_raw_e2b_dev_matches_manifest', 'test_score_e5_run_edit1_preregistered_shipping_rule', 'test_p7_dataset_builders', 'test_p7_phase1_ref_http_roundtrip', 'test_score_p7_fail_1e6_drift_in_g1_and_g4'}


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="needs run artefacts that are not part of this repository")
    for item in items:
        if item.name.split("[")[0] in NEEDS_RUN_ARTEFACTS or item.fspath.basename in ("test_p7.py", "test_e4b_data.py"):
            item.add_marker(skip)
