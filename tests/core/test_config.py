"""Tests for the persistent Config class."""

from rayforge.core.config import Config
from rayforge.core.vectorization_spec import LayerSource


class TestSetupCompletedFlag:
    def test_defaults_to_false(self):
        config = Config()
        assert config.setup_completed is False

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_setup_completed(True)
        assert len(calls) == 1

        # Setting the same value again must not re-emit.
        config.set_setup_completed(True)
        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_setup_completed(True)
        data = config.to_dict()
        assert data["setup_completed"] is True

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)
        assert restored.setup_completed is True

    def test_absent_key_falls_back_to_false(self):
        """Older configs without the key must not crash on load."""
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.setup_completed is False


class TestUsageConsent:
    def test_unanswered_is_not_consented(self):
        """Tracking stays off until the prompt is answered."""
        config = Config()
        assert config.has_consented_tracking is False
        assert config.has_declined_tracking is False

    def test_accept_records_consent(self):
        config = Config()
        config.set_usage_consent(True)
        assert config.has_consented_tracking is True

    def test_decline_disables_tracking(self):
        config = Config()
        config.set_usage_consent(False)
        assert config.has_consented_tracking is False
        assert config.has_declined_tracking is True

    def test_stale_consent_requires_reanswer(self):
        """Consent predating the current policy date must be re-asked."""
        config = Config()
        config.usage_consent_date = "2020-01-01T00:00:00+00:00"
        assert config.has_consented_tracking is False
        assert config.has_declined_tracking is False

    def test_round_trip(self):
        config = Config()
        config.set_usage_consent(True)
        restored = Config.from_dict(
            config.to_dict(), get_machine_by_id=lambda mid: None
        )
        assert restored.has_consented_tracking is True


class TestGestureBindings:
    def test_defaults_to_empty(self):
        config = Config()
        assert config.gesture_bindings == {}

    def test_set_binding_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_gesture_binding("canvas2d", "pan", "drag+primary")
        assert len(calls) == 1
        assert config.gesture_bindings == {"canvas2d": {"pan": "drag+primary"}}

        # Setting the same value again must not re-emit.
        config.set_gesture_binding("canvas2d", "pan", "drag+primary")
        assert len(calls) == 1

    def test_set_unassign_stores_none(self):
        config = Config()
        config.set_gesture_binding("canvas2d", "pan", None)
        assert config.gesture_bindings == {"canvas2d": {"pan": None}}

    def test_reset_binding_removes_entry(self):
        config = Config()
        config.set_gesture_binding("canvas2d", "pan", "drag+primary")
        config.set_gesture_binding("canvas2d", "zoom", "scroll")
        config.changed.connect(lambda sender, **kw: None, weak=False)

        config.reset_gesture_binding("canvas2d", "pan")
        assert config.gesture_bindings == {"canvas2d": {"zoom": "scroll"}}

        config.reset_gesture_binding("canvas2d", "zoom")
        assert config.gesture_bindings == {}

    def test_reset_missing_binding_is_noop(self):
        config = Config()
        config.reset_gesture_binding("canvas2d", "pan")
        assert config.gesture_bindings == {}

    def test_round_trip(self):
        config = Config()
        config.set_gesture_binding("canvas2d", "pan", "drag+primary")
        config.set_gesture_binding("canvas2d", "context_menu", None)
        data = config.to_dict()
        assert data["gesture_bindings"] == {
            "canvas2d": {"pan": "drag+primary", "context_menu": None}
        }

        restored = Config.from_dict(data, get_machine_by_id=lambda m: None)
        assert restored.gesture_bindings == {
            "canvas2d": {"pan": "drag+primary", "context_menu": None}
        }

    def test_absent_key_falls_back_to_empty(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda m: None)
        assert restored.gesture_bindings == {}

    def test_malformed_entries_are_dropped(self):
        restored = Config.from_dict(
            {
                "gesture_bindings": {
                    "canvas2d": "not-a-dict",
                    "canvas3d": {"orbit": 42, "pan": "drag+middle"},
                }
            },
            get_machine_by_id=lambda m: None,
        )
        assert restored.gesture_bindings == {
            "canvas3d": {"pan": "drag+middle"}
        }


class TestWatchSourceFiles:
    def test_defaults_to_true(self):
        assert Config().watch_source_files is True

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_watch_source_files(False)
        config.set_watch_source_files(False)

        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_watch_source_files(False)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)

        assert data["watch_source_files"] is False
        assert restored.watch_source_files is False

    def test_absent_key_falls_back_to_true(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.watch_source_files is True


class TestPreventSleepWhileWorking:
    def test_defaults_to_true(self):
        assert Config().prevent_sleep_while_working is True

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_prevent_sleep_while_working(False)
        config.set_prevent_sleep_while_working(False)

        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_prevent_sleep_while_working(False)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)

        assert data["prevent_sleep_while_working"] is False
        assert restored.prevent_sleep_while_working is False

    def test_absent_key_falls_back_to_true(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.prevent_sleep_while_working is True


class TestShopMode:
    def test_defaults_to_false(self):
        assert Config().shop_mode is False

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_shop_mode(True)
        config.set_shop_mode(True)

        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_shop_mode(True)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)

        assert data["shop_mode"] is True
        assert restored.shop_mode is True

    def test_absent_key_falls_back_to_false(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.shop_mode is False


class TestAddonUpdateChecks:
    def test_defaults_to_true(self):
        assert Config().check_for_addon_updates is True

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_check_for_addon_updates(False)
        config.set_check_for_addon_updates(False)

        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_check_for_addon_updates(False)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)

        assert data["check_for_addon_updates"] is False
        assert restored.check_for_addon_updates is False

    def test_absent_key_falls_back_to_true(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.check_for_addon_updates is True


class TestExternalAddonServices:
    def test_defaults_to_true(self):
        assert Config().external_addon_services_enabled is True

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_external_addon_services_enabled(False)
        config.set_external_addon_services_enabled(False)

        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_external_addon_services_enabled(False)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)

        assert data["external_addon_services_enabled"] is False
        assert restored.external_addon_services_enabled is False

    def test_absent_key_falls_back_to_true(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.external_addon_services_enabled is True


class TestImportLayerSource:
    def test_defaults_to_none(self):
        config = Config()
        assert config.import_layer_source is None

    def test_setter_emits_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_import_layer_source(LayerSource.COLORS)
        assert len(calls) == 1

        # Setting the same value again must not re-emit.
        config.set_import_layer_source(LayerSource.COLORS)
        assert len(calls) == 1

    def test_round_trip(self):
        config = Config()
        config.set_import_layer_source(LayerSource.COLORS)
        data = config.to_dict()
        assert data["import_layer_source"] == "colors"

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)
        assert restored.import_layer_source == LayerSource.COLORS

    def test_round_trip_none(self):
        config = Config()
        data = config.to_dict()
        assert data["import_layer_source"] is None

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)
        assert restored.import_layer_source is None

    def test_absent_key_falls_back_to_none(self):
        """Older configs without the key must not crash on load."""
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.import_layer_source is None

    def test_invalid_value_falls_back_to_none(self):
        restored = Config.from_dict(
            {"import_layer_source": "bogus"},
            get_machine_by_id=lambda mid: None,
        )
        assert restored.import_layer_source is None


class TestSidebar:
    def test_defaults(self):
        config = Config()
        assert config.sidebar_visible is True
        assert config.sidebar_width == 300
        assert config.sidebar_parts_visible is True
        assert config.sidebar_parts_height == 220

    def test_setters_emit_changed_once(self):
        config = Config()
        calls = []

        def on_changed(sender, **kwargs):
            calls.append(sender)

        config.changed.connect(on_changed, weak=False)

        config.set_sidebar_visible(False)
        config.set_sidebar_visible(False)
        config.set_sidebar_width(280)
        config.set_sidebar_width(280)
        config.set_sidebar_parts_visible(False)
        config.set_sidebar_parts_visible(False)
        config.set_sidebar_parts_height(240)
        config.set_sidebar_parts_height(240)

        assert len(calls) == 4

    def test_width_is_sanitized(self):
        config = Config()
        config.set_sidebar_width(-10)
        assert config.sidebar_width == 0

    def test_parts_height_is_sanitized(self):
        config = Config()
        config.set_sidebar_parts_height(-10)
        assert config.sidebar_parts_height == 0

    def test_round_trip(self):
        config = Config()
        config.set_sidebar_visible(False)
        config.set_sidebar_width(260)
        config.set_sidebar_parts_visible(False)
        config.set_sidebar_parts_height(180)
        data = config.to_dict()

        restored = Config.from_dict(data, get_machine_by_id=lambda mid: None)
        assert restored.sidebar_visible is False
        assert restored.sidebar_width == 260
        assert restored.sidebar_parts_visible is False
        assert restored.sidebar_parts_height == 180

    def test_absent_keys_fall_back_to_defaults(self):
        restored = Config.from_dict({}, get_machine_by_id=lambda mid: None)
        assert restored.sidebar_visible is True
        assert restored.sidebar_width == 300
        assert restored.sidebar_parts_visible is True
        assert restored.sidebar_parts_height == 220
