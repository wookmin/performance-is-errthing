from __future__ import annotations

from analyze_dataset import analyze_dataset


def test_profiles_each_split(make_project) -> None:
    root = make_project()
    result = analyze_dataset(root, root / "data.yaml")
    assert result.reason is None
    assert result.profile["source"] == "data.yaml"
    assert result.profile["splits"]["train"] == {"images": 4, "labels": 4, "empty_labels": 1, "malformed_labels": 0}
    assert result.profile["splits"]["val"] == {"images": 2, "labels": 2, "empty_labels": 0, "malformed_labels": 0}
    assert "test" not in result.profile["splits"]


def test_counts_instances_per_class_by_name(make_project) -> None:
    root = make_project()
    assert analyze_dataset(root, root / "data.yaml").profile["class_counts"] == {"person": 4, "cup": 2}


def test_flags_malformed_labels(make_project) -> None:
    root = make_project(train_images={
        "a.jpg": "0 0.5 0.5 0.2",
        "b.jpg": "7 0.5 0.5 0.2 0.2",
        "c.jpg": "0 1.5 0.5 0.2 0.2",
        "d.jpg": "x 0.5 0.5 0.2 0.2",
        "e.jpg": "1 0.5 0.5 0.2 0.2",
    })
    split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
    assert split["malformed_labels"] == 4


def test_image_without_label_file(make_project) -> None:
    root = make_project(train_images={"a.jpg": "0 0.5 0.5 0.2 0.2", "b.jpg": None})
    split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
    assert split == {"images": 2, "labels": 1, "empty_labels": 0, "malformed_labels": 0}


def test_val_split_hash_is_stable_and_order_independent(make_project) -> None:
    root = make_project()
    first = analyze_dataset(root, root / "data.yaml").val_split_hash
    assert first.startswith("sha256:")
    assert analyze_dataset(root, root / "data.yaml").val_split_hash == first


def test_val_split_hash_changes_with_file_list(make_project) -> None:
    root = make_project()
    before = analyze_dataset(root, root / "data.yaml").val_split_hash
    (root / "datasets/robot/images/val/extra.jpg").write_bytes(b"extra")
    assert analyze_dataset(root, root / "data.yaml").val_split_hash != before


class TestLeakage:
    def test_exact_duplicate_across_splits_is_error(self, make_project) -> None:
        root = make_project()
        source = root / "datasets/robot/images/train/s1_0001.jpg"
        (root / "datasets/robot/images/val/copy.jpg").write_bytes(source.read_bytes())
        findings = analyze_dataset(root, root / "data.yaml").findings
        duplicate = next(f for f in findings if f["check"] == "exact_duplicate")
        assert duplicate["severity"] == "ERROR"
        assert duplicate["count"] == 1
        assert duplicate["examples"] == ["train/s1_0001.jpg = val/copy.jpg"]

    def test_duplicate_within_one_split_is_not_leakage(self, make_project) -> None:
        root = make_project()
        source = root / "datasets/robot/images/train/s1_0001.jpg"
        (root / "datasets/robot/images/train/copy.jpg").write_bytes(source.read_bytes())
        findings = analyze_dataset(root, root / "data.yaml").findings
        assert not [f for f in findings if f["check"] == "exact_duplicate"]

    def test_session_overlap_is_warning(self, make_project) -> None:
        root = make_project(val_images={"s1_0099.jpg": "0 0.5 0.5 0.2 0.2"})
        findings = analyze_dataset(root, root / "data.yaml").findings
        overlap = next(f for f in findings if f["check"] == "session_overlap")
        assert overlap["severity"] == "WARNING"
        assert overlap["count"] == 1
        assert overlap["examples"] == ["s1"]

    def test_single_shared_prefix_is_not_a_signal(self, make_project) -> None:
        root = make_project(
            train_images={"img_0001.jpg": "0 0.5 0.5 0.2 0.2"},
            val_images={"img_0002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        findings = analyze_dataset(root, root / "data.yaml").findings
        assert not [f for f in findings if f["check"] == "session_overlap"]

    def test_custom_session_pattern(self, make_project) -> None:
        root = make_project(
            train_images={"cam1-run7-001.jpg": "0 0.5 0.5 0.2 0.2", "cam2-run1-001.jpg": ""},
            val_images={"cam1-run7-002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        result = analyze_dataset(root, root / "data.yaml", session_pattern=r"^(cam\d+-run\d+)-\d+$")
        overlap = next(f for f in result.findings if f["check"] == "session_overlap")
        assert overlap["examples"] == ["cam1-run7"]


class TestRefusal:
    def test_missing_split_directory(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/missing\nnames: [a]\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "val" in result.reason

    def test_names_missing(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/val\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "names" in result.reason

    def test_corrupted_yaml(self, make_project) -> None:
        root = make_project(data_yaml_text="train: [unclosed\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert result.reason

    def test_split_as_list_file(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: train.txt\nval: images/val\nnames: [person, cup]\n")
        (root / "datasets/robot/train.txt").write_text("./images/train/s1_0001.jpg\nimages/train/s1_0002.jpg\n")
        split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
        assert split["images"] == 2
        assert split["labels"] == 2
