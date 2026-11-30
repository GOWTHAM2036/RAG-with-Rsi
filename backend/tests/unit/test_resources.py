import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from evorag import resources
from evorag.config import Settings
from evorag.errors import ResourceUnavailable
from evorag.resources import GIB, ResourceManager


def test_busy_and_release_after_exception() -> None:
    manager = ResourceManager(Settings(), lambda: 3 * GIB)

    def attempt() -> None:
        with manager.generation_slot():
            pass

    with pytest.raises(RuntimeError, match="job failed"), manager.generation_slot():
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(ResourceUnavailable):
            pool.submit(attempt).result(timeout=2)
        raise RuntimeError("job failed")
    attempt()


def test_ram_rejection_does_not_leak_slot() -> None:
    readings = iter((None, 3 * GIB - 1, 3 * GIB))
    manager = ResourceManager(Settings(), lambda: next(readings))
    for _ in range(2):
        with pytest.raises(ResourceUnavailable, match="RAM"), manager.generation_slot():
            pytest.fail("admission should fail")
    with manager.generation_slot():
        pass


def test_storage_budget(tmp_path: Path) -> None:
    manager = ResourceManager(Settings())
    with pytest.raises(ValueError):
        manager.check_storage(used_bytes=-1, additional_bytes=0, path=tmp_path)
    with pytest.raises(ResourceUnavailable, match="budget"):
        manager.check_storage(used_bytes=20 * GIB, additional_bytes=1, path=tmp_path)
    with patch.object(resources, "available_disk", side_effect=[None, 0, 1]):
        for _ in range(2):
            with pytest.raises(ResourceUnavailable, match="disk"):
                manager.check_storage(used_bytes=0, additional_bytes=1, path=tmp_path)
        manager.check_storage(used_bytes=0, additional_bytes=1, path=tmp_path)


def test_missing_telemetry(tmp_path: Path) -> None:
    with (
        patch("psutil.virtual_memory", side_effect=PermissionError),
        patch("shutil.disk_usage", side_effect=OSError),
        patch("shutil.which", return_value=None),
    ):
        assert resources.resource_report(tmp_path) == resources.ResourceReport(None, None, None)
    with patch("shutil.which", return_value="nvidia-smi"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 2)):
            assert resources.nvidia_gpus() is None
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "GPU A\n")):
            assert resources.nvidia_gpus() == ("GPU A",)
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "3892\n")):
            assert resources.available_gpu_vram() == 3892 * 1024 * 1024


def test_coordinator_gpu_offload_and_resident_dedup() -> None:
    import asyncio
    from types import SimpleNamespace

    from evorag.coordinator import Coordinator
    from evorag.inference_types import ModelInfo

    model = ModelInfo(name="qwen3:4b", digest="d1", size_bytes=2_497_293_931, vram_bytes=0)

    class _FakeProvider:
        def __init__(self, resident: tuple[ModelInfo, ...] = ()) -> None:
            self._resident = resident

        async def models(self) -> tuple[ModelInfo, ...]:
            return (model,)

        async def resident(self) -> tuple[ModelInfo, ...]:
            return self._resident

        async def show(self, name: str) -> SimpleNamespace:
            return SimpleNamespace(generation=True, embedding=False)

    settings = Settings()

    async def _check() -> None:
        # 1) CPU-only (no VRAM): requires 3 GiB + 2.33 GiB + 0.5 GiB + 0.5 GiB ~= 6.33 GiB
        coord_cpu = Coordinator(
            settings,
            _FakeProvider(),  # type: ignore[arg-type]
            ram_probe=lambda: 4 * GIB,
            vram_probe=lambda: None,
        )
        rep_cpu = await coord_cpu.admission("qwen3:4b")
        assert rep_cpu["admitted"] is False and rep_cpu["reason"] == "insufficient_memory"
        assert rep_cpu["required_ram_bytes"] == 6_792_261_227

        # 2) GPU VRAM (3892 MiB free) offloads weights+KV, preserving 3.5 GiB host RAM floor
        coord_gpu = Coordinator(
            settings,
            _FakeProvider(),  # type: ignore[arg-type]
            ram_probe=lambda: 4 * GIB,
            vram_probe=lambda: 3892 * 1024 * 1024,
        )
        rep_gpu = await coord_gpu.admission("qwen3:4b")
        assert rep_gpu["admitted"] is True and rep_gpu["reason"] == "admitted"
        assert rep_gpu["required_ram_bytes"] == int(3.5 * GIB)

        # 3) Different model resident blocks admission
        other = ModelInfo(name="other:7b", digest="d2", size_bytes=4 * GIB, vram_bytes=0)
        coord_other = Coordinator(
            settings,
            _FakeProvider((other,)),  # type: ignore[arg-type]
            ram_probe=lambda: 8 * GIB,
            vram_probe=lambda: 3892 * 1024 * 1024,
        )
        rep_other = await coord_other.admission("qwen3:4b")
        assert rep_other["admitted"] is False and rep_other["reason"] == "model_already_resident"

        # 4) Same model already CPU-resident avoids double-counting its weights
        same_cpu = ModelInfo(name="qwen3:4b", digest="d1", size_bytes=2_497_293_931, vram_bytes=0)
        coord_same = Coordinator(
            settings,
            _FakeProvider((same_cpu,)),  # type: ignore[arg-type]
            ram_probe=lambda: 4 * GIB + 100 * 1024 * 1024,
            vram_probe=lambda: None,
        )
        rep_same = await coord_same.admission("qwen3:4b")
        assert rep_same["admitted"] is True and rep_same["required_ram_bytes"] == 4 * GIB

    asyncio.run(_check())
