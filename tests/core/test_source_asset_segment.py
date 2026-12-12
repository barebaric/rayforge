from raygeo.geo import Geometry

from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.vectorization_spec import TraceSpec


class TestSourceAssetSegment:
    def test_clone_with_geometry(self):
        # Setup
        original_geo = Geometry()
        original_geo.move_to(0, 0)
        original_geo.line_to(1, 1)

        spec = TraceSpec(threshold=0.5)
        modifiers = [{"type": "blur", "radius": 2}]

        segment = SourceAssetSegment(
            source_asset_uid="uid-123",
            pristine_geometry=original_geo,
            import_spec=ImportSpec(spec),
            image_modifier_chain=modifiers,
        )

        # New geometry for clone
        new_geo = Geometry()
        new_geo.move_to(0, 0)
        new_geo.line_to(0.5, 0.5)

        # Execute
        clone = segment.clone_with_geometry(new_geo)

        # Verify basic properties
        assert clone.source_asset_uid == segment.source_asset_uid
        assert clone.pristine_geometry is new_geo
        assert clone.pristine_geometry is not original_geo

        # Verify Deep Copy of mutable fields
        assert clone.import_spec == segment.import_spec
        assert clone.import_spec is not segment.import_spec

        assert clone.image_modifier_chain == segment.image_modifier_chain
        assert clone.image_modifier_chain is not segment.image_modifier_chain

        # Modify clone, verify original matches
        # Use assert isinstance for type narrowing to satisfy static analysis
        clone_spec = clone.import_spec.vectorization
        assert isinstance(clone_spec, TraceSpec)
        assert isinstance(segment.import_spec.vectorization, TraceSpec)

        clone_spec.threshold = 0.9
        assert segment.import_spec.vectorization.threshold == 0.5

        clone.image_modifier_chain.append({"type": "invert"})
        assert len(segment.image_modifier_chain) == 1

    def test_layer_ids_round_trip(self):
        segment = SourceAssetSegment(
            source_asset_uid="uid-123",
            import_spec=ImportSpec(TraceSpec()),
            layer_id="name",
            layer_ids=("name", "inside"),
        )

        data = segment.to_dict()
        assert data["layer_ids"] == ["name", "inside"]

        restored = SourceAssetSegment.from_dict(data)
        assert restored.layer_ids == ("name", "inside")
        assert restored.all_layer_ids == ("name", "inside")

    def test_a_single_layer_falls_back_to_the_placement_layer(self):
        segment = SourceAssetSegment(
            source_asset_uid="uid-123",
            import_spec=ImportSpec(TraceSpec()),
            layer_id="name",
        )

        data = segment.to_dict()
        assert "layer_ids" not in data

        restored = SourceAssetSegment.from_dict(data)
        assert restored.layer_ids == ()
        assert restored.all_layer_ids == ("name",)
