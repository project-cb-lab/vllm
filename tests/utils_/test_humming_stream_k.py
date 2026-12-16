# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.utils.humming import without_stream_k


def test_without_stream_k_list_of_ranges():
    config = [
        [0, 16, {"use_stream_k": True, "block_shape": [16, 128, 128]}],
        [16, 1 << 30, {"use_stream_k": False, "block_shape": [64, 128, 128]}],
        [8, 16, {"block_shape": [32, 128, 128]}],
    ]
    result = without_stream_k(config)
    assert [entry[:2] for entry in result] == [entry[:2] for entry in config]
    assert all(entry[2]["use_stream_k"] is False for entry in result)
    assert result[0][2]["block_shape"] == [16, 128, 128]
    # The input is left as it was.
    assert config[0][2]["use_stream_k"] is True
    assert "use_stream_k" not in config[2][2]


def test_without_stream_k_single_config():
    assert without_stream_k({"use_stream_k": True, "num_stages": 4}) == {
        "use_stream_k": False,
        "num_stages": 4,
    }


def test_moe_use_stream_k_env(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_HUMMING_MOE_USE_STREAM_K", raising=False)
    assert envs.VLLM_HUMMING_MOE_USE_STREAM_K is True
    monkeypatch.setenv("VLLM_HUMMING_MOE_USE_STREAM_K", "0")
    assert envs.VLLM_HUMMING_MOE_USE_STREAM_K is False
