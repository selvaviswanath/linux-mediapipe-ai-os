"""
Unit tests for the settings / config system.
"""
from __future__ import annotations

import os
import tempfile

import pytest

from gesture_control.config.settings import AppConfig, CameraConfig, GestureConfig


class TestAppConfigDefaults:
    def test_default_camera_device(self):
        cfg = AppConfig()
        assert cfg.camera.device_id == 0

    def test_default_backend(self):
        cfg = AppConfig()
        assert cfg.action.backend == "auto"

    def test_to_dict_is_serializable(self):
        cfg = AppConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "camera" in d
        assert "gesture" in d


class TestEnvOverrides:
    def test_camera_device_env(self, monkeypatch):
        monkeypatch.setenv("GCL_CAMERA_DEVICE", "2")
        cfg = AppConfig.from_env()
        assert cfg.camera.device_id == 2

    def test_backend_env(self, monkeypatch):
        monkeypatch.setenv("GCL_ACTION_BACKEND", "xdotool")
        cfg = AppConfig.from_env()
        assert cfg.action.backend == "xdotool"

    def test_log_level_env(self, monkeypatch):
        monkeypatch.setenv("GCL_LOG_LEVEL", "DEBUG")
        cfg = AppConfig.from_env()
        assert cfg.logging.level == "DEBUG"

    def test_invalid_env_ignored(self, monkeypatch, caplog):
        import logging
        monkeypatch.setenv("GCL_CAMERA_DEVICE", "NOT_AN_INT")
        with caplog.at_level(logging.WARNING):
            cfg = AppConfig.from_env()
        assert cfg.camera.device_id == 0   # Falls back to default
        assert any("GCL_CAMERA_DEVICE" in r.message for r in caplog.records)


class TestYAMLConfig:
    def test_yaml_merge(self, monkeypatch, tmp_path):
        try:
            import yaml
        except ImportError:
            pytest.skip("PyYAML not installed")

        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(
            "camera:\n"
            "  device_id: 3\n"
            "  width: 1920\n"
            "gesture:\n"
            "  cooldown_seconds: 1.5\n"
        )
        monkeypatch.setenv("GCL_CONFIG_FILE", str(config_file))
        cfg = AppConfig.from_env()
        assert cfg.camera.device_id == 3
        assert cfg.camera.width == 1920
        assert cfg.gesture.cooldown_seconds == 1.5

    def test_missing_yaml_file_warns(self, monkeypatch, caplog):
        import logging
        monkeypatch.setenv("GCL_CONFIG_FILE", "/nonexistent/path/config.yaml")
        with caplog.at_level(logging.WARNING):
            try:
                import yaml
                cfg = AppConfig.from_env()
                assert any("not found" in r.message for r in caplog.records)
            except ImportError:
                pytest.skip("PyYAML not installed")
