from PIL import Image

from synthetic import smooth_image
from solarsense_ml.data.hashing import dhash, hamming
from solarsense_ml.data.manifest import build_manifest
from solarsense_ml.tasks import rgb_condition


def _manifest(root):
    return build_manifest(root, rgb_condition.CLASS_MAP)


def test_paths_are_posix_relative(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    assert not df["path"].str.contains("\\\\", regex=False).any()
    assert not df["path"].str.contains("dataset/").any()
    assert "Clean/img_0.jpg" in set(df["path"])


def test_non_class_folders_and_non_images_are_skipped(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    assert not df["path"].str.startswith("Unknown/").any()
    assert not df["path"].str.endswith(".ini").any()


def test_new_subfolder_maps_to_bird_drop(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    assert set(df[df["path"].str.startswith("Bird-drop/New/")]["label"]) == {"bird_drop"}


def test_exact_and_resized_copies_collapse_to_one_representative(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    for original, copy in [("Clean/img_0.jpg", "Clean/copy_of_0.jpg"), ("Dusty/img_0.jpg", "Dusty/small_0.jpg")]:
        a, b = df.set_index("path").loc[[original, copy]].itertuples()
        assert a.dup_cluster == b.dup_cluster
        assert sorted([a.is_representative, b.is_representative]) == [False, True]
        assert {a.exclude_reason, b.exclude_reason} == {"", "duplicate"}
    # the larger image wins
    assert df.set_index("path").at["Dusty/img_0.jpg", "is_representative"]


def test_cross_label_cluster_is_excluded(synthetic_dataset):
    df = _manifest(synthetic_dataset).set_index("path")
    assert df.at["Clean/conflict.jpg", "exclude_reason"] == "label_conflict"
    assert df.at["Dusty/conflict.jpg", "exclude_reason"] == "label_conflict"
    assert not df.loc[["Clean/conflict.jpg", "Dusty/conflict.jpg"], "is_representative"].any()


def test_corrupt_file_marked_unreadable(synthetic_dataset):
    df = _manifest(synthetic_dataset).set_index("path")
    assert df.at["Physical-Damage/broken.jpg", "exclude_reason"] == "unreadable"


def test_rgba_png_with_jpg_extension_is_readable(synthetic_dataset):
    df = _manifest(synthetic_dataset).set_index("path")
    assert df.at["Snow-Covered/rgba.jpg", "exclude_reason"] == ""
    assert df.at["Snow-Covered/rgba.jpg", "is_representative"]


def test_group_id_contains_dup_cluster(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    assert (df.groupby("dup_cluster")["group_id"].nunique() == 1).all()


def test_representatives_are_one_per_clean_cluster(synthetic_dataset):
    df = _manifest(synthetic_dataset)
    usable = df[df["exclude_reason"].isin(["", "duplicate"])]
    assert (usable.groupby("dup_cluster")["is_representative"].sum() == 1).all()
    # 6 classes x 6 + 2 in New + rgba = 39 unique usable images
    assert df["is_representative"].sum() == 39


def test_dhash_survives_resize():
    img = smooth_image(123)
    assert hamming(dhash(img), dhash(img.resize((61, 47)))) <= 2
    assert hamming(dhash(img), dhash(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))) > 10
