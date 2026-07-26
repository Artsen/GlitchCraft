import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from glitchcraft.image_assets import ImageOutputStore, ImageSourceStore


def create_source(store: ImageSourceStore, path: Path, index: int = 0):
    path.write_bytes(b"image")
    return store.create(
        path=path,
        original_name=f"source-{index}.png",
        display_name=f"source-{index}.png",
        width=2,
        height=3,
        image_format="PNG",
        mime_type="image/png",
        seed=index,
    )


def test_source_ids_are_opaque_unique_and_thread_safe(tmp_path: Path) -> None:
    store = ImageSourceStore()

    def add(index: int) -> str:
        return create_source(store, tmp_path / f"{index}.png", index).id

    with ThreadPoolExecutor(max_workers=8) as executor:
        identifiers = list(executor.map(add, range(40)))
    assert len(set(identifiers)) == 40
    assert all(len(identifier) >= 32 for identifier in identifiers)
    assert len(store) == 40


def test_source_lease_prevents_cleanup_until_released(tmp_path: Path) -> None:
    store = ImageSourceStore(maximum_age=10)
    source = create_source(store, tmp_path / "source.png")
    with store.lease(source.id):
        assert store.cleanup_expired(now=source.created_at + 11) == 0
        assert source.path.exists()
    assert store.cleanup_expired(now=source.created_at + 11) == 1
    assert store.get(source.id) is None
    assert not source.path.exists()


def test_missing_file_and_expired_records_are_unavailable(tmp_path: Path) -> None:
    store = ImageSourceStore(maximum_age=1)
    source = create_source(store, tmp_path / "source.png")
    source.path.unlink()
    assert store.get(source.id) is None

    expired = create_source(store, tmp_path / "expired.png")
    time.sleep(0.01)
    assert store.cleanup_expired(now=expired.created_at + 2) == 1


def test_output_store_tracks_recipe_and_known_path(tmp_path: Path) -> None:
    path = tmp_path / "output.png"
    path.write_bytes(b"output")
    store = ImageOutputStore()
    output = store.create(
        path=path,
        source_id="source",
        display_name="result.png",
        recipe_json='{"seed":1}',
        seed=1,
        width=10,
        height=20,
    )
    assert store.get(output.id) == output
    assert path.resolve() in store.known_paths()
