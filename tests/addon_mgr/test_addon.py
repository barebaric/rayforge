import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml

from rayforge.core.addon_mgr.addon import (
    Addon,
    AddonAuthor,
    AddonMaturity,
    AddonMetadata,
    AddonProvides,
    AddonValidationError,
    is_official_addon_url,
    parse_maturity,
)
from rayforge.shared.util.versioning import UnknownVersion, get_git_tag_version

TEST_VERSION = "1.0.0"


class TestAddonMetadata:
    def test_from_registry_entry_valid(self):
        """Test creating metadata from registry dictionary."""
        data = {
            "display_name": "My Addon",
            "description": "A test addon",
            "depends": ["rayforge>=0.27.0,~0.27"],
            "author": {"name": "Test User", "email": "test@example.com"},
            "repository": "https://github.com/example/repo",
            "version": "1.0.0",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.name == "my_addon"
        assert meta.display_name == "My Addon"
        assert meta.author.name == "Test User"
        assert meta.url == "https://github.com/example/repo"
        assert meta.depends == ["rayforge>=0.27.0,~0.27"]

    def test_from_registry_entry_with_string_depends(self):
        """Test handling string depends field."""
        data = {
            "display_name": "My Addon",
            "depends": "rayforge>=0.27.0",
            "author": "Test User <test@example.com>",
            "version": "1.0.0",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.depends == ["rayforge>=0.27.0"]
        assert meta.author.name == "Test User"
        assert meta.author.email == "test@example.com"

    def test_from_registry_entry_with_string_author(self):
        """Test handling string author field without email."""
        data = {
            "display_name": "My Addon",
            "depends": [],
            "author": "Test User",
            "version": "1.0.0",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.author.name == "Test User"
        assert meta.author.email == ""

    def test_from_registry_entry_missing_optional_fields(self):
        """Test handling missing optional fields."""
        data = {"depends": []}
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.description == ""
        assert meta.author.name == ""
        assert meta.author.email == ""

    def test_from_registry_entry_parses_consent(self):
        data = {
            "depends": [],
            "consent": {
                "text": "This addon sends data.",
                "url": "https://example.com/privacy",
            },
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.consent is not None
        assert meta.consent.text == "This addon sends data."
        assert meta.consent.url == "https://example.com/privacy"

    def test_from_registry_entry_without_consent(self):
        meta = AddonMetadata.from_registry_entry("my_addon", {"depends": []})
        assert meta.consent is None

    def test_from_registry_entry_detail_fields(self):
        """The registry provides detail-view content for addons."""
        data = {
            "depends": [],
            "long_description": "A longer description.",
            "screenshots": [
                "https://raw.githubusercontent.com/o/r/v1.0.0/a.png",
                "https://raw.githubusercontent.com/o/r/v1.0.0/b.png",
            ],
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.long_description == "A longer description."
        assert meta.screenshots == data["screenshots"]

    def test_from_registry_entry_detail_fields_default_empty(self):
        """Addons without detail content parse to empty defaults."""
        data = {"depends": []}
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.long_description == ""
        assert meta.screenshots == []

    def test_from_registry_entry_screenshots_filters_invalid(self):
        """Only absolute HTTP(S) URLs survive parsing."""
        data = {
            "depends": [],
            "screenshots": [
                "https://example.com/a.png",
                "file:///etc/passwd",
                "relative/path.png",
                42,
                "",
            ],
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.screenshots == ["https://example.com/a.png"]

    def test_from_registry_entry_screenshots_wrong_type(self):
        """A non-list screenshots field is ignored."""
        data = {"depends": [], "screenshots": "not-a-list"}
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.screenshots == []

    def test_from_registry_entry_official_flag(self):
        """The registry can mark an addon as official."""
        data = {
            "depends": [],
            "author": {"name": "Test User", "email": "test@example.com"},
            "official": True,
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.official is True
        assert meta.is_official is True

    def test_from_registry_entry_official_defaults_to_false(self):
        """Addons are community addons unless marked official."""
        data = {
            "depends": [],
            "author": {"name": "Test User", "email": "test@example.com"},
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.official is False
        assert meta.is_official is False

    def test_is_official_via_repository_url(self):
        """Addons hosted by the Rayforge team are official."""
        data = {
            "depends": [],
            "author": {"name": "Test User", "email": "test@example.com"},
            "repository": "https://github.com/barebaric/rayforge-addon-x",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.official is False
        assert meta.is_official is True

    def test_is_not_official_via_community_repository_url(self):
        """Addons hosted elsewhere remain community addons."""
        data = {
            "depends": [],
            "author": {"name": "Test User", "email": "test@example.com"},
            "repository": "https://github.com/someone/rayforge-addon-x",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.is_official is False


class TestIsOfficialAddonUrl:
    def test_team_repository_is_official(self):
        assert is_official_addon_url(
            "https://github.com/barebaric/rayforge-addon-deepnest"
        )

    def test_team_repository_with_git_suffix(self):
        assert is_official_addon_url(
            "https://github.com/barebaric/rayforge-addon-deepnest.git"
        )

    def test_team_repository_with_trailing_slash(self):
        assert is_official_addon_url(
            "https://github.com/barebaric/rayforge-addon-deepnest/"
        )

    def test_other_owner_is_not_official(self):
        assert not is_official_addon_url(
            "https://github.com/someone/rayforge-addon-x"
        )

    def test_similar_owner_prefix_is_not_official(self):
        assert not is_official_addon_url(
            "https://github.com/barebaric-evil/rayforge-addon-x"
        )

    def test_empty_url_is_not_official(self):
        assert not is_official_addon_url("")
        assert not is_official_addon_url(None)

    def test_to_dict(self):
        """Test converting metadata to dictionary."""
        meta = AddonMetadata(
            name="test",
            description="Test addon",
            version="1.0.0",
            depends=["rayforge>=0.27.0"],
            author=AddonAuthor(name="Test", email="test@test.com"),
            provides=AddonProvides(),
        )
        d = meta.to_dict()
        assert d["name"] == "test"
        assert d["version"] == "1.0.0"

    def test_to_dict_with_unknown_version(self):
        """Test converting metadata with UnknownVersion to dictionary."""
        meta = AddonMetadata(
            name="test",
            description="Test addon",
            version=UnknownVersion,
            depends=["rayforge>=0.27.0"],
            author=AddonAuthor(name="Test", email="test@test.com"),
            provides=AddonProvides(),
        )
        d = meta.to_dict()
        assert d["version"] is None

    def test_from_registry_entry_structured_versions(self):
        """Test parsing structured version entries from registry."""
        data = {
            "display_name": "My Addon",
            "description": "A test addon",
            "depends": [],
            "author": {"name": "Test", "email": "t@t.com"},
            "repository": "https://github.com/example/repo",
            "latest_stable": "v1.0.0",
            "api_version": 16,
            "versions": [
                {"version": "v1.0.0", "api_version": 16},
                {"version": "v0.9.0", "api_version": 13},
            ],
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert len(meta.version_entries) == 2
        assert meta.version_entries[0]["version"] == "v1.0.0"
        assert meta.version_entries[0]["api_version"] == 16
        assert meta.version_entries[1]["version"] == "v0.9.0"
        assert meta.version_entries[1]["api_version"] == 13

    def test_from_registry_entry_legacy_string_versions(self):
        """Test parsing legacy string-based version entries."""
        data = {
            "display_name": "My Addon",
            "depends": [],
            "author": {"name": "Test", "email": "t@t.com"},
            "versions": ["v1.0.0", "v0.9.0"],
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert len(meta.version_entries) == 2
        assert meta.version_entries[0] == {"version": "v1.0.0"}
        assert meta.version_entries[1] == {"version": "v0.9.0"}

    def test_from_registry_entry_no_versions_key(self):
        """Test that missing versions key yields empty list."""
        data = {
            "display_name": "My Addon",
            "depends": [],
            "author": {"name": "Test", "email": "t@t.com"},
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.version_entries == []

    def test_from_registry_entry_parses_maturity(self):
        """Test parsing maturity from registry entry."""
        data = {
            "display_name": "My Addon",
            "depends": [],
            "author": {"name": "Test", "email": "t@t.com"},
            "maturity": "experimental",
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.maturity == AddonMaturity.EXPERIMENTAL

    def test_from_registry_entry_missing_maturity_defaults_to_stable(self):
        """Test that missing maturity defaults to stable."""
        data = {
            "display_name": "My Addon",
            "depends": [],
            "author": {"name": "Test", "email": "t@t.com"},
        }
        meta = AddonMetadata.from_registry_entry("my_addon", data)
        assert meta.maturity == AddonMaturity.STABLE

    def test_to_dict_serializes_maturity(self):
        """Test that to_dict serializes maturity as a lowercase string."""
        meta = AddonMetadata(
            name="test",
            description="Test addon",
            version="1.0.0",
            depends=[],
            author=AddonAuthor(name="Test", email="test@test.com"),
            provides=AddonProvides(),
            maturity=AddonMaturity.EXPERIMENTAL,
        )
        d = meta.to_dict()
        assert d["maturity"] == "experimental"

    def test_parse_maturity_unknown_falls_back_to_stable(self):
        """Test that unknown maturity values fall back to stable."""
        assert parse_maturity("broken") == AddonMaturity.STABLE
        assert parse_maturity("") == AddonMaturity.STABLE
        assert parse_maturity(42) == AddonMaturity.STABLE
        assert parse_maturity(None) == AddonMaturity.STABLE
        assert parse_maturity("EXPERIMENTAL") == AddonMaturity.EXPERIMENTAL


class TestAddon:
    def test_load_from_directory_success(self):
        """Test loading an addon from a directory."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "author": {"name": "Me", "email": "me@me.com"},
                "provides": {"worker": "main.py"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.metadata.name == data["name"]
            assert addon.root_path == path
            assert addon.metadata.version == TEST_VERSION
            assert addon.metadata.provides.worker == "main.py"
            assert addon.metadata.maturity == AddonMaturity.STABLE

    def test_load_from_directory_parses_maturity(self):
        """Test loading an addon with an explicit maturity."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "author": {"name": "Me", "email": "me@me.com"},
                "provides": {"worker": "main.py"},
                "maturity": "experimental",
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.metadata.maturity == AddonMaturity.EXPERIMENTAL

    def test_load_from_directory_parses_long_description(self):
        """Installed manifests can carry a long description."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "author": {"name": "Me", "email": "me@me.com"},
                "provides": {"worker": "main.py"},
                "long_description": "Details about the addon.",
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.metadata.long_description == (
                "Details about the addon."
            )

    def test_load_from_directory_parses_screenshots(self):
        """Local manifests list repo-relative screenshot paths."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "author": {"name": "Me", "email": "me@me.com"},
                "provides": {"worker": "main.py"},
                "screenshots": [
                    "docs/screenshots/one.png",
                    "../escape.png",
                    "/absolute.png",
                    "https://example.com/x.png",
                    42,
                ],
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.metadata.screenshots == ["docs/screenshots/one.png"]

    def test_load_missing_metadata(self):
        """Test error when metadata file is missing."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            pytest.raises(FileNotFoundError),
        ):
            Addon.load_from_directory(Path(tmp), version=TEST_VERSION)

    def test_validate_success_simple(self):
        """Test basic validation passes."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")

            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.validate() is True

    def test_validate_rejects_invalid_module_path(self):
        """Test validation rejects invalid module paths."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")

            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main:my_plugin"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "not a valid module path" in str(exc.value)

    def test_validate_missing_module(self):
        """Test validation fails if module is not found."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "nonexistent"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "not found" in str(exc.value)

    def test_validate_path_traversal(self):
        """Test asset path security check."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "hack_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Bad", "email": "bad@bad.com"},
                "provides": {"assets": [{"path": "../../../etc/passwd"}]},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "Invalid asset path" in str(exc.value)

    def test_validate_invalid_depends(self):
        """Test validation fails for invalid depends format."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,", ",test"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError):
                addon.validate()

    def test_validate_wrong_api_version(self):
        """Test validation fails for api_version below minimum."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
                "api_version": 0,
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "Unsupported api_version" in str(exc.value)

    def test_validate_api_version_not_integer(self):
        """Test validation fails if api_version is not an integer."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
                "api_version": "1",
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "must be an integer" in str(exc.value)

    def test_validate_api_version_too_high(self):
        """Test validation fails for api_version above maximum."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
                "api_version": 999,
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            with pytest.raises(AddonValidationError) as exc:
                addon.validate()
            assert "Unsupported api_version" in str(exc.value)

    def test_validate_with_unknown_version(self):
        """Test validation passes with UnknownVersion."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.py").write_text("def my_plugin(): pass")
            data = {
                "name": "test_pkg",
                "depends": ["rayforge>=0.27.0,~0.27"],
                "author": {"name": "Me", "email": "me@example.com"},
                "provides": {"worker": "main"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=UnknownVersion)
            assert addon.validate() is True
            assert addon.metadata.version is UnknownVersion

    def test_load_from_directory_backward_compat_backend_key(self):
        """Test that legacy 'backend' key in manifest is still accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {
                "name": "test_pkg",
                "author": {"name": "Me", "email": "me@me.com"},
                "provides": {"backend": "main.py"},
            }
            with open(path / "rayforge-addon.yaml", "w") as f:
                yaml.dump(data, f)

            addon = Addon.load_from_directory(path, version=TEST_VERSION)
            assert addon.metadata.provides.worker == "main.py"


class TestGetGitTagVersion:
    def test_raises_when_gitpython_not_installed(self):
        """Test raises RuntimeError when GitPython is not installed."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (
                patch.dict(sys.modules, {"git": None, "git.Repo": None}),
                patch(
                    "rayforge.shared.util.versioning.importlib.import_module",
                    side_effect=ImportError,
                ),
                pytest.raises(RuntimeError, match="GitPython"),
            ):
                get_git_tag_version(path)

    def test_raises_when_not_git_repository(self):
        """Test raises RuntimeError when directory is not a git repo."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            mock_git = MagicMock()
            mock_git.Repo.side_effect = Exception("Not a git repo")

            with (
                patch.dict(sys.modules, {"git": mock_git}),
                pytest.raises(RuntimeError, match="Failed to get"),
            ):
                get_git_tag_version(path)

    def test_raises_when_no_tags(self):
        """Test raises RuntimeError when git repo has no tags."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            mock_repo = MagicMock()
            mock_repo.tags = []
            mock_git = MagicMock()
            mock_git.Repo.return_value = mock_repo

            with (
                patch.dict(sys.modules, {"git": mock_git}),
                pytest.raises(RuntimeError, match="No git tags found"),
            ):
                get_git_tag_version(path)

    def test_returns_latest_tag_name(self):
        """Test returns the name of the latest git tag by commit datetime."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)

            now = datetime.now(UTC)
            earlier = now - timedelta(hours=1)

            tag1 = Mock()
            tag1.name = "v1.0.0"
            tag1.commit.committed_datetime = earlier

            tag2 = Mock()
            tag2.name = "v2.0.0"
            tag2.commit.committed_datetime = now

            mock_repo = MagicMock()
            mock_repo.tags = [tag1, tag2]
            mock_git = MagicMock()
            mock_git.Repo.return_value = mock_repo

            with patch.dict(sys.modules, {"git": mock_git}):
                result = get_git_tag_version(path)
                assert result == "v2.0.0"

    def test_returns_latest_tag_unordered(self):
        """Test correctly orders tags regardless of list order."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)

            now = datetime.now(UTC)
            earlier = now - timedelta(hours=1)
            earliest = now - timedelta(hours=2)

            tag1 = Mock()
            tag1.name = "v3.0.0"
            tag1.commit.committed_datetime = now

            tag2 = Mock()
            tag2.name = "v1.0.0"
            tag2.commit.committed_datetime = earliest

            tag3 = Mock()
            tag3.name = "v2.0.0"
            tag3.commit.committed_datetime = earlier

            mock_repo = MagicMock()
            mock_repo.tags = [tag2, tag3, tag1]
            mock_git = MagicMock()
            mock_git.Repo.return_value = mock_repo

            with patch.dict(sys.modules, {"git": mock_git}):
                result = get_git_tag_version(path)
                assert result == "v3.0.0"

    def test_raises_on_exception(self):
        """Test raises RuntimeError when an exception occurs."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            mock_git = MagicMock()
            mock_git.Repo.side_effect = Exception("Git error")

            with (
                patch.dict(sys.modules, {"git": mock_git}),
                pytest.raises(RuntimeError, match="Git error"),
            ):
                get_git_tag_version(path)
