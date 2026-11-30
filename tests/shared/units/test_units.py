from unittest.mock import MagicMock, patch

import pytest

from rayforge.core.config import Config
from rayforge.shared.units.definitions import (
    get_base_unit_for_quantity,
    get_unit,
    get_units_for_quantity,
)
from rayforge.shared.units.engine import engine
from rayforge.shared.units.formatter import (
    get_default_grid_step_mm,
    get_display_unit_settings,
    get_preferred_unit_factor,
)
from rayforge.shared.units.system import UnitSystem, inches_to_mm


def test_length_units():
    """Test that length units are properly defined and convertible."""
    print("Testing length units...")

    # Test that length units are registered
    units = get_units_for_quantity("length")
    print(f"Found {len(units)} length units")

    # Test that we have the expected units
    expected_units = ["mm", "cm", "m", "in", "ft"]
    unit_names = [u.name for u in units]

    for expected in expected_units:
        assert expected in unit_names, f"Expected unit {expected} not found"

    # Test base unit
    base_unit = get_base_unit_for_quantity("length")
    assert base_unit is not None, "No base unit found for length"
    assert base_unit.name == "mm", (
        f"Expected base unit mm, got {base_unit.name}"
    )

    # Test unit conversions
    test_cases = [
        (1000.0, "mm", "cm", 100.0),
        (1000.0, "mm", "m", 1.0),
        (25.4, "mm", "in", 1.0),
        (1.0, "m", "mm", 1000.0),
        (1.0, "in", "mm", 25.4),
        (1.0, "ft", "mm", 304.8),
    ]

    for value, from_unit, to_unit, expected in test_cases:
        result, _ = engine.convert(value, from_unit, to_unit)
        assert abs(result - expected) < 0.01, (
            f"Conversion failed: {value} {from_unit} -> {to_unit}, "
            f"expected {expected}, got {result}"
        )

    print("✓ Length units test passed")


def test_direct_imperial_length_conversions():
    """Imperial length units convert directly between each other."""
    test_cases = [
        (12.0, "in", "ft", 1.0),
        (1.0, "ft", "in", 12.0),
        (3.0, "ft", "yd", 1.0),
        (5280.0, "ft", "mi", 1.0),
        (1.0, "mi", "in", 63360.0),
    ]

    for value, from_unit, to_unit, expected in test_cases:
        result, result_unit = engine.convert(value, from_unit, to_unit)
        assert result_unit == to_unit
        assert result == pytest.approx(expected)


def test_direct_imperial_speed_conversions():
    """Compound units use the same direct imperial conversions."""
    result, result_unit = engine.convert(60.0, "in/min", "ft/min")
    assert result_unit == "ft/min"
    assert result == pytest.approx(5.0)


def test_speed_units():
    """Test that speed units are properly defined and convertible."""
    print("Testing speed units...")

    # Test that speed units are registered
    units = get_units_for_quantity("speed")
    print(f"Found {len(units)} speed units")

    # Test that we have the expected units
    expected_units = ["mm/min", "mm/s", "in/min", "in/s"]
    unit_names = [u.name for u in units]

    for expected in expected_units:
        assert expected in unit_names, f"Expected unit {expected} not found"

    # Test base unit
    base_unit = get_base_unit_for_quantity("speed")
    assert base_unit is not None, "No base unit found for speed"
    assert base_unit.name == "mm/min", (
        f"Expected base unit mm/min, got {base_unit.name}"
    )

    # Test unit conversions
    test_cases = [
        (60.0, "mm/s", "mm/min", 3600.0),
        (1.0, "mm/min", "mm/s", 0.01667),
        (25.4, "mm/min", "in/min", 1.0),
        (1.0, "in/min", "mm/min", 25.4),
    ]

    for value, from_unit, to_unit, expected in test_cases:
        result, _ = engine.convert(value, from_unit, to_unit)
        assert abs(result - expected) < 0.01, (
            f"Conversion failed: {value} {from_unit} -> {to_unit}, "
            f"expected {expected}, got {result}"
        )

    print("✓ Speed units test passed")


def test_acceleration_units():
    """Test that acceleration units are properly defined and convertible."""
    print("Testing acceleration units...")

    # Test that acceleration units are registered
    units = get_units_for_quantity("acceleration")
    print(f"Found {len(units)} acceleration units")

    # Test that we have the expected units
    expected_units = ["mm/s²", "cm/s²", "m/s²", "in/s²", "ft/s²"]
    unit_names = [u.name for u in units]

    for expected in expected_units:
        assert expected in unit_names, f"Expected unit {expected} not found"

    # Test base unit
    base_unit = get_base_unit_for_quantity("acceleration")
    assert base_unit is not None, "No base unit found for acceleration"
    assert base_unit.name == "mm/s²", (
        f"Expected base unit mm/s², got {base_unit.name}"
    )

    # Test unit conversions
    test_cases = [
        (1000, "mm/s²", "cm/s²", 100.0),
        (1000, "mm/s²", "m/s²", 1.0),
        (1000, "mm/s²", "in/s²", 39.37),
        (1.0, "m/s²", "mm/s²", 1000.0),
        (1.0, "in/s²", "mm/s²", 25.4),
    ]

    for value, from_unit, to_unit, expected in test_cases:
        result, _ = engine.convert(value, from_unit, to_unit)
        assert abs(result - expected) < 0.01, (
            f"Conversion failed: {value} {from_unit} -> {to_unit}, "
            f"expected {expected}, got {result}"
        )

    print("✓ Acceleration units test passed")


def test_config_integration():
    """Test that unit preferences are properly integrated with the config."""
    print("Testing config integration...")

    # Test config integration
    config = Config()

    # Test that all quantities are in unit preferences
    assert "length" in config.unit_preferences, (
        "Length not in unit preferences"
    )
    assert "speed" in config.unit_preferences, "Speed not in unit preferences"
    assert "acceleration" in config.unit_preferences, (
        "Acceleration not in unit preferences"
    )

    # Test default values
    assert config.unit_preferences["length"] == "mm", (
        f"Expected mm, got {config.unit_preferences['length']}"
    )
    assert config.unit_preferences["speed"] == "mm/min", (
        f"Expected mm/min, got {config.unit_preferences['speed']}"
    )
    assert config.unit_preferences["acceleration"] == "mm/s²", (
        f"Expected mm/s², got {config.unit_preferences['acceleration']}"
    )

    print("✓ Config integration test passed")


def test_unit_conversion_methods():
    """Test the unit conversion methods on Unit objects."""
    print("Testing unit conversion methods...")

    # Test length units
    mm_unit = get_unit("mm")
    cm_unit = get_unit("cm")

    assert mm_unit is not None, "mm unit not found"
    assert cm_unit is not None, "cm unit not found"

    # Test to_base conversion
    value_in_cm = 10.0  # 10 cm
    value_in_mm = cm_unit.to_base(value_in_cm)
    assert abs(value_in_mm - 100.0) < 0.01, (
        f"Base conversion failed: expected 100, got {value_in_mm}"
    )

    # Test from_base conversion
    value_in_mm = 100.0  # 100 mm (already in base units)
    value_in_cm = cm_unit.from_base(value_in_mm)
    assert abs(value_in_cm - 10.0) < 0.01, (
        f"From base conversion failed: expected 10, got {value_in_cm}"
    )

    # Test acceleration units
    mm_acc_unit = get_unit("mm/s²")
    cm_acc_unit = get_unit("cm/s²")

    assert mm_acc_unit is not None, "mm/s² unit not found"
    assert cm_acc_unit is not None, "cm/s² unit not found"

    # Test to_base conversion for acceleration
    value_in_cm_acc = 100.0  # 100 cm/s²
    value_in_mm_acc = cm_acc_unit.to_base(value_in_cm_acc)
    assert abs(value_in_mm_acc - 1000.0) < 0.01, (
        f"Base conversion failed: expected 1000, got {value_in_mm_acc}"
    )

    print("✓ Unit conversion methods test passed")


def test_engine_normalization():
    """Test the engine's unit symbol normalization."""
    print("Testing engine normalization...")

    # Test length unit normalization
    assert engine.normalize_unit_symbol("millimeter") == "mm"
    assert engine.normalize_unit_symbol("inches") == "in"
    assert engine.normalize_unit_symbol("feet") == "ft"

    # Test compound unit normalization
    assert engine.normalize_unit_symbol("mm/second") == "mm/s"
    assert engine.normalize_unit_symbol("in/min") == "in/min"

    print("✓ Engine normalization test passed")


def test_all():
    """Run all unit tests."""
    print("Running comprehensive unit tests...\n")

    test_length_units()
    test_speed_units()
    test_acceleration_units()
    test_config_integration()
    test_unit_conversion_methods()
    test_engine_normalization()

    print("\nAll tests passed! ✅")


def test_unit_system_scale_from_mm():
    assert UnitSystem.METRIC.scale_from_mm == 1.0
    assert abs(UnitSystem.IMPERIAL.scale_from_mm - 1.0 / 25.4) < 1e-12
    # 10 mm -> inches
    assert abs(10.0 * UnitSystem.IMPERIAL.scale_from_mm - 0.3937) < 1e-4


def test_inches_to_mm():
    """Test that inch values convert to mm."""
    assert inches_to_mm(1.0) == 25.4
    assert inches_to_mm(2.0) == pytest.approx(50.8)
    assert inches_to_mm(0.5) == pytest.approx(12.7)


def _mock_length_preference(unit_name: str):
    """Builds a mocked context whose config prefers the given length unit."""
    config = Config()
    config.unit_preferences["length"] = unit_name
    ctx = MagicMock()
    ctx.config = config
    return ctx


def test_get_preferred_unit_factor():
    """Each preferred length unit maps to the correct number of mm."""
    cases = {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "in": 25.4,
        "ft": 304.8,
    }
    for unit_name, expected in cases.items():
        with patch(
            "rayforge.shared.units.formatter.get_context",
            return_value=_mock_length_preference(unit_name),
        ):
            factor = get_preferred_unit_factor("length")
            assert factor == pytest.approx(expected), (
                f"Factor for {unit_name} should be {expected}, got {factor}"
            )


def test_get_default_grid_step_mm():
    """Grid step is one preferred unit, except mm which keeps 10mm."""
    cases = {
        "mm": 10.0,
        "cm": 10.0,
        "m": 1000.0,
        "in": 25.4,
        "ft": 304.8,
    }
    for unit_name, expected in cases.items():
        with patch(
            "rayforge.shared.units.formatter.get_context",
            return_value=_mock_length_preference(unit_name),
        ):
            step = get_default_grid_step_mm()
            assert step == pytest.approx(expected), (
                f"Grid step for {unit_name} should be {expected}, got {step}"
            )


def _mock_speed_preference(unit_name: str):
    """Builds a mocked context whose config prefers the given speed unit."""
    config = Config()
    config.unit_preferences["speed"] = unit_name
    ctx = MagicMock()
    ctx.config = config
    return ctx


def test_get_display_unit_settings_speed_units():
    """Each preferred speed unit yields the right name, factor, precision."""
    cases = {
        "mm/min": ("mm/min", 1.0, 0),
        "mm/s": ("mm/s", 60.0, 1),
        "in/min": ("in/min", 25.4, 1),
        "in/s": ("in/s", 1524.0, 2),
    }
    for unit_name, (label, factor, precision) in cases.items():
        with patch(
            "rayforge.shared.units.formatter.get_context",
            return_value=_mock_speed_preference(unit_name),
        ):
            result = get_display_unit_settings("speed")
            assert result == (label, pytest.approx(factor), precision), (
                f"Settings for {unit_name} should be "
                f"{(label, factor, precision)}, got {result}"
            )


def test_get_display_unit_settings_falls_back_to_base_unit():
    """An unknown preference falls back to the quantity's base unit."""
    with patch(
        "rayforge.shared.units.formatter.get_context",
        return_value=_mock_speed_preference("furlongs/fortnight"),
    ):
        result = get_display_unit_settings("speed")
    assert result == ("mm/min", 1.0, 0)


if __name__ == "__main__":
    test_all()
    test_unit_system_scale_from_mm()
