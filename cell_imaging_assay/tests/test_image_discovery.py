"""Directory symlinks retain input paths without cycles or duplicate batches."""

import pytest

from incucyte_cells.images import discover_image_directories


def test_linked_tree_with_ancestor_and_self_loops(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    external = tmp_path / "external"
    frame = external / "field"
    frame.mkdir(parents=True)
    (frame / "image.TIF").write_bytes(b"discovery only")
    (source / "experiment").symlink_to(external, target_is_directory=True)
    (frame / "self").symlink_to(frame, target_is_directory=True)
    (frame / "ancestor").symlink_to(source, target_is_directory=True)
    assert discover_image_directories(source) == [source / "experiment" / "field"]


def test_duplicate_links_and_real_directory_are_processed_once(tmp_path):
    real = tmp_path / "z_real"
    real.mkdir()
    (real / "frame.tiff").write_bytes(b"discovery only")
    (tmp_path / "a_link").symlink_to(real, target_is_directory=True)
    (tmp_path / "b_link").symlink_to(real, target_is_directory=True)
    assert discover_image_directories(tmp_path) == [tmp_path / "a_link"]


def test_output_subtree_and_aliases_are_excluded(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "frame.tif").write_bytes(b"discovery only")
    output = tmp_path / "output"
    nested = output / "nested"
    nested.mkdir(parents=True)
    (nested / "generated.tif").write_bytes(b"not input")
    (source / "output_alias").symlink_to(output, target_is_directory=True)
    (source / "nested_alias").symlink_to(nested, target_is_directory=True)
    assert discover_image_directories(source, output) == [source]


def test_generated_directory_alias_and_broken_link_are_skipped(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    results = tmp_path / "Results"
    results.mkdir()
    (results / "mask.tif").write_bytes(b"not input")
    (source / "alias").symlink_to(results, target_is_directory=True)
    (source / "missing").symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises(ValueError, match="No TIFF images found"):
        discover_image_directories(source)
