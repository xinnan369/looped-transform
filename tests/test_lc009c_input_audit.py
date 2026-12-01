import json

from scripts.lc009c_input_audit import bind_index, fingerprint


def test_exact_binding_and_seal(tmp_path):
    repository, native, seal = (tmp_path / name for name in ("repo", "native", "seal"))
    for path in (repository, native):
        path.write_bytes(b"retained cohort index\n")
    record = fingerprint(repository)
    seal.write_text(json.dumps({"image_index": record}), encoding="utf-8")

    result = bind_index(repository, native, record["sha256"], seal)
    assert result["status"] == "INDEX_BOUND"
    assert result["archive_seal"] == result["native"] == result["repository"]


def test_malformed_digest_blocks_even_when_all_observations_agree(tmp_path):
    index, seal = tmp_path / "index", tmp_path / "seal"
    index.write_bytes(b"retained cohort index\n")
    record = fingerprint(index)
    seal.write_text(json.dumps({"image_index": record}), encoding="utf-8")

    result = bind_index(index, index, record["sha256"][:-6], seal)
    assert result["status"] == "BLOCKED"
    assert result["issue_digest_characters"] == 58
    assert result["reasons"] == ["INVALID_ISSUE_SHA256", "REPOSITORY_SHA256_MISMATCH", "NATIVE_SHA256_MISMATCH"]


def test_missing_or_corrupted_native_index_blocks(tmp_path):
    repository, native = tmp_path / "repo", tmp_path / "native"
    repository.write_bytes(b"retained cohort index\n")
    digest = fingerprint(repository)["sha256"]
    assert bind_index(repository, native, digest)["reasons"] == ["NATIVE_INDEX_UNAVAILABLE"]
    native.write_bytes(b"corrupted cohort index\n")
    assert bind_index(repository, native, digest)["reasons"] == ["NATIVE_SHA256_MISMATCH"]
