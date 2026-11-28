import os

import pytest

os.environ["LLM_ENABLED"] = "false"  # tests never call a real provider


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    from src.pipeline.pipeline import SupportPipeline
    return SupportPipeline(tmp_path_factory.mktemp("log"), run_id="TEST")
