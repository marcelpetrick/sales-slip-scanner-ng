"""Offline tests for the resumable benchmark."""

from unittest.mock import patch

import pytest

from localVisionModelTest import benchmark as bm


def result(trials):
    return {"trials": trials}


def trial(image="a.jpg", correct=True, latency=1.0, error=None):
    return {"image": image, "correct": correct, "wall_seconds": latency, "error": error}


def test_errors_remain_in_accuracy_denominator():
    spec = bm.MODELS[0]
    row = bm.summary(spec, result([trial(), trial(correct=False, error="timeout")]))
    assert row["accuracy"] == 0.5
    assert row["errors"] == 1


def test_stable_receipt_requires_every_run_correct():
    spec = bm.MODELS[0]
    row = bm.summary(spec, result([trial(), trial(), trial(correct=False)]))
    assert row["stable"] == 0


def test_recommend_smallest_model_within_speed_margin():
    rows = [
        {
            "model": "fast",
            "name": "Fast",
            "total": 9,
            "accuracy": 1,
            "stable": 3,
            "warm": 1.0,
            "size_gb": 4,
        },
        {
            "model": "small",
            "name": "Small",
            "total": 9,
            "accuracy": 1,
            "stable": 3,
            "warm": 1.4,
            "size_gb": 2,
        },
    ]
    assert bm.recommend(rows)["model"] == "small"


def test_missing_model_never_downloads_without_permission():
    with (
        patch.object(bm, "installed", return_value={}),
        patch.object(bm.ollama, "pull") as pull,
        pytest.raises(RuntimeError, match="allow-downloads"),
    ):
        bm.pull(bm.MODELS[0], False, 10)
    pull.assert_not_called()


def test_capacity_check_uses_size_plus_reserve():
    with (
        patch.object(bm, "installed", return_value={}),
        patch.object(bm, "free_gb", return_value=11),
        pytest.raises(RuntimeError, match="required"),
    ):
        bm.pull(bm.MODELS[0], True, 10)


def test_cli_requires_explicit_selection():
    with pytest.raises(SystemExit):
        bm.parse_args([])


def test_catalog_contains_fifteen_local_models():
    assert len(bm.MODELS) == 15


@pytest.fixture
def benchmark_workspace(tmp_path, monkeypatch):
    from PIL import Image

    images = tmp_path / "images"
    images.mkdir()
    for name in ("slip0_7949.jpg", "slip1_2841.jpg", "slip2_1093.jpg"):
        Image.new("RGB", (20, 10), "white").save(images / name)

    monkeypatch.setattr(bm, "IMAGES", images)
    monkeypatch.setattr(bm, "RESULT_JSON", tmp_path / "results.json")
    monkeypatch.setattr(bm, "RESULT_MD", tmp_path / "results.md")
    monkeypatch.setattr(bm, "RESULT_PDF", tmp_path / "results.pdf")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    return tmp_path


def test_benchmark_cli_rejects_all_with_explicit_model(capsys):
    with pytest.raises(SystemExit) as exc:
        bm.parse_args(["--all", "--model", bm.MODELS[0].model])
    assert exc.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_atomic_results_keep_checkpoint_when_replace_fails(tmp_path):
    checkpoint = tmp_path / "results.json"
    bm.atomic_json(checkpoint, {"finished": False})
    with (
        patch.object(bm.os, "replace", side_effect=OSError("read-only")),
        pytest.raises(OSError, match="read-only"),
    ):
        bm.atomic_json(checkpoint, {"finished": True})
    assert checkpoint.read_text(encoding="utf-8") == '{\n  "finished": false\n}\n'
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_storage_path_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    with patch.object(bm.Path, "exists", return_value=True):
        assert bm.storage_path() == bm.Path("/usr/share/ollama/.ollama/models")
    with (
        patch.object(bm.Path, "exists", return_value=False),
        patch.object(bm.Path, "home", return_value=tmp_path),
    ):
        assert bm.storage_path() == tmp_path / ".ollama/models"
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "models"))
    assert bm.storage_path() == tmp_path / "models"


def test_free_space_uses_existing_ancestor(tmp_path):
    with patch.object(
        bm.shutil, "disk_usage", return_value=type("Disk", (), {"free": 4 * 1024**3})()
    ) as usage:
        assert bm.free_gb(tmp_path / "missing" / "models") == 4
    usage.assert_called_once_with(tmp_path)


@pytest.mark.parametrize("journal_available", [True, False])
def test_environment_probes_are_optional(monkeypatch, journal_available):
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)

    def check_output(command, **_kwargs):
        if journal_available and command[0] == "journalctl":
            return "OLLAMA_FLASH_ATTENTION:true OLLAMA_MODELS:/models "
        if command[0] == "ollama":
            return "ollama version 0.31.2\n"
        raise FileNotFoundError(command[0])

    with (
        patch.object(bm.subprocess, "check_output", side_effect=check_output),
        patch.object(bm, "storage_path", return_value=bm.Path("/fallback")),
        patch.object(bm, "free_gb", return_value=12.345),
    ):
        actual = bm.environment()
    assert actual["flash_attention"] == ("true" if journal_available else "false")
    assert actual["model_storage"] == ("/models" if journal_available else "/fallback")
    assert actual["ollama"] == "ollama version 0.31.2"
    assert actual["gpu"] == "unavailable: nvidia-smi"
    assert actual["free_gb_start"] == 12.35


def test_pull_reports_distinct_nonempty_download_statuses(capsys):
    from types import SimpleNamespace

    spec = bm.MODELS[0]
    statuses = ["checking", "checking", "", "complete"]
    with (
        patch.object(bm, "installed", return_value={}),
        patch.object(bm, "free_gb", return_value=100),
        patch.object(bm.time, "monotonic", side_effect=[10, 12]),
        patch.object(
            bm.ollama,
            "pull",
            return_value=[SimpleNamespace(status=s) for s in statuses],
        ) as pull,
    ):
        assert bm.pull(spec, True, 10) == 2
    pull.assert_called_once_with(spec.model, stream=True)
    assert capsys.readouterr().out.splitlines() == [
        "  pull: checking",
        "  pull: complete",
    ]


@pytest.mark.usefixtures("benchmark_workspace")
def test_resume_rejects_changed_run_metadata(monkeypatch):
    monkeypatch.setattr(bm, "installed", dict)
    environment = {
        "ollama": "original",
        "gpu": "gpu",
        "flash_attention": "false",
        "kv_cache": "f16",
    }
    monkeypatch.setattr(bm, "environment", environment.copy)
    specs = bm.MODELS[:1]
    checkpoint = bm.new_results(specs, 2)
    assert set(checkpoint["images"]) == {
        "slip0_7949.jpg",
        "slip1_2841.jpg",
        "slip2_1093.jpg",
    }
    assert checkpoint["images"]["slip0_7949.jpg"]["expected_cents"] == 7949
    bm.validate(checkpoint, specs, 2)
    with pytest.raises(RuntimeError, match="runs_per_image changed"):
        bm.validate(checkpoint, specs, 3)
    environment["ollama"] = "new"
    with pytest.raises(RuntimeError, match="environment ollama changed"):
        bm.validate(checkpoint, specs, 2)


def test_benchmark_reports_and_resumes_without_repeating_trials(
    benchmark_workspace, monkeypatch
):
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    specs = bm.MODELS[:6]
    monkeypatch.setattr(bm, "MODELS", specs)
    winner, protected, shared, poor, unavailable, partial = specs
    original = {
        winner.model: {"digest": "winner", "size": 1},
        protected.model: {"digest": "shared", "size": 2},
    }
    models = original.copy()

    def pull(model, *, stream):
        assert stream is True
        if model == unavailable.model:
            raise OSError("download failed")
        models[model] = {
            "digest": "shared" if model == shared.model else model,
            "size": 42,
        }
        return [SimpleNamespace(status="complete")]

    responses = iter(("79,49", "28,41", "10,93"))

    def chat(*, model, **kwargs):
        assert kwargs["think"] is False
        assert kwargs["messages"][0]["images"][0]
        if model == partial.model:
            raise OSError("model read failed")
        return SimpleNamespace(
            message=SimpleNamespace(
                content=next(responses) if model == winner.model else "0,00"
            ),
            total_duration=300_000_000,
        )

    def generate(*, model, prompt, keep_alive):
        assert prompt == ""
        assert keep_alive == 0
        if model in (poor.model, partial.model):
            assert model in models

    def delete(model):
        models.pop(model)

    api = SimpleNamespace(
        list=lambda: SimpleNamespace(
            models=[
                SimpleNamespace(model=model, **info) for model, info in models.items()
            ]
        ),
        chat=Mock(side_effect=chat),
        pull=Mock(side_effect=pull),
        generate=Mock(side_effect=generate),
        delete=Mock(side_effect=delete),
    )
    monkeypatch.setattr(bm, "ollama", api)
    monkeypatch.setattr(
        bm,
        "environment",
        lambda: {
            "ollama": "test",
            "gpu": "offline",
            "flash_attention": "false",
            "kv_cache": "f16",
        },
    )
    monkeypatch.setattr(bm, "free_gb", lambda _path: 100)
    args = ["--all", "--runs", "1", "--allow-downloads", "--evict-poor"]
    assert bm.main([*args, "--fresh"]) == 0
    data = json.loads(bm.RESULT_JSON.read_text(encoding="utf-8"))
    assert data["installed_before"] == original
    assert data["models"][winner.model]["trials"][0]["api_total_seconds"] == 0.3
    assert data["models"][winner.model]["trials"][0]["load_seconds"] is None
    assert data["models"][unavailable.model]["status"] == "failed"
    assert (
        data["models"][partial.model]["trials"][0]["error"]
        == "OSError: model read failed"
    )
    assert [action["model"] for action in data["storage_actions"]] == [
        poor.model,
        partial.model,
    ]
    assert set(models) == {winner.model, protected.model, shared.model}
    assert winner.name in bm.RESULT_MD.read_text(encoding="utf-8")
    assert bm.RESULT_PDF.read_bytes().startswith(b"%PDF")
    assert {path.suffix for path in benchmark_workspace.iterdir()} == {
        "",
        ".json",
        ".md",
        ".pdf",
    }

    api.chat.reset_mock()
    assert bm.main(args[:-1]) == 0
    api.chat.assert_not_called()
    resumed = json.loads(bm.RESULT_JSON.read_text(encoding="utf-8"))
    assert (
        resumed["models"][winner.model]["trials"]
        == data["models"][winner.model]["trials"]
    )


@pytest.mark.usefixtures("benchmark_workspace")
def test_benchmark_interrupt_persists_checkpoint_and_restores_handler(monkeypatch):
    import json

    spec = bm.MODELS[0]
    previous = bm.signal.getsignal(bm.signal.SIGTERM)
    monkeypatch.setattr(bm, "environment", dict)
    monkeypatch.setattr(bm, "installed", dict)

    def interrupt_pull(*_args):
        handler = bm.signal.getsignal(bm.signal.SIGTERM)
        handler(bm.signal.SIGTERM, None)

    monkeypatch.setattr(bm, "pull", interrupt_pull)
    assert bm.main(["--model", spec.model, "--runs", "1"]) == 130
    assert bm.signal.getsignal(bm.signal.SIGTERM) is previous
    checkpoint = json.loads(bm.RESULT_JSON.read_text(encoding="utf-8"))
    assert checkpoint["completed_at"] is None
    assert checkpoint["models"][spec.model]["trials"] == []
    assert not bm.RESULT_PDF.exists()


def test_benchmark_entry_point_exposes_help(benchmark_workspace, monkeypatch, capsys):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", [bm.__file__, "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(bm.__file__, run_name="__main__")
    assert exc.value.code == 0
    assert "--allow-downloads" in capsys.readouterr().out
    assert not bm.RESULT_JSON.exists()


@pytest.mark.usefixtures("benchmark_workspace")
def test_benchmark_reports_when_no_model_qualifies(monkeypatch):
    spec = bm.MODELS[0]
    monkeypatch.setattr(bm, "installed", dict)
    monkeypatch.setattr(
        bm,
        "environment",
        lambda: {
            "ollama": "test",
            "gpu": "offline",
            "flash_attention": "false",
            "kv_cache": "f16",
        },
    )
    data = bm.new_results([spec], 1)
    data["models"][spec.model]["trials"] = [trial(correct=False)]
    assert bm.recommend(bm.ranked(data, [spec])) is None
    bm.write_markdown(data, [spec])
    bm.write_pdf(data, [spec])
    assert "Recommendation: **none**" in bm.RESULT_MD.read_text(encoding="utf-8")
    assert bm.RESULT_PDF.read_bytes().startswith(b"%PDF")
