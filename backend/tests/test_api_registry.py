from api_helpers import image_bytes, make_client, save_tiny_artifact


def served_version(models_dir, **settings) -> str | None:
    with make_client(models_dir, **settings) as c:
        return c.get("/api/v1/health").json()["models"]["rgb_condition"]["version"]


def test_serves_best_group_cv_score_not_newest(tmp_path):
    save_tiny_artifact(tmp_path, "20260101-0000-efficientnet_b0", cv_macro_f1=0.80)
    save_tiny_artifact(tmp_path, "20260201-0000-convnext_tiny", cv_macro_f1=0.70)  # newer but worse
    assert served_version(tmp_path) == "20260101-0000-efficientnet_b0"


def test_versions_without_cv_metrics_rank_last_then_newest_wins(tmp_path):
    save_tiny_artifact(tmp_path, "20260101-0000-a", cv_macro_f1=0.5)
    save_tiny_artifact(tmp_path, "20260301-0000-b")  # no metrics (e.g. smoke run)
    assert served_version(tmp_path) == "20260101-0000-a"
    save_tiny_artifact(tmp_path, "20260401-0000-c")
    save_tiny_artifact(tmp_path / "only_unscored", "20260101-0000-x")
    save_tiny_artifact(tmp_path / "only_unscored", "20260201-0000-y")
    assert served_version(tmp_path / "only_unscored") == "20260201-0000-y"


def test_pinned_version_overrides_best(tmp_path):
    save_tiny_artifact(tmp_path, "20260101-0000-a", cv_macro_f1=0.9)
    save_tiny_artifact(tmp_path, "20260201-0000-b", cv_macro_f1=0.1)
    assert served_version(tmp_path, rgb_condition_version="20260201-0000-b") == "20260201-0000-b"


def test_folder_missing_weights_is_skipped_not_a_crash(tmp_path):
    save_tiny_artifact(tmp_path, "20260101-0000-a", cv_macro_f1=0.5)
    broken = save_tiny_artifact(tmp_path, "20260201-0000-b", cv_macro_f1=0.9)
    (broken / "weights.pt").unlink()  # half-copied from Drive
    assert served_version(tmp_path) == "20260101-0000-a"


def test_dinov2_style_vit_wins_on_cv_over_the_cnn_and_serves_heatmaps(tmp_path):
    """The real setup: the E1 CNN stays installed as a fallback; the ViT probe has the better group-CV score."""
    save_tiny_artifact(tmp_path, "20261222-2104-efficientnet_b0", cv_macro_f1=0.679)
    save_tiny_artifact(tmp_path, "20261222-2212-dinov2_probe", cv_macro_f1=0.867, backbone="vit_tiny_patch16_224")
    with make_client(tmp_path) as c:
        r = c.post("/api/v1/inspections/rgb-condition?explain=true", files={"file": ("p.jpg", image_bytes(), "image/jpeg")})
    body = r.json()
    assert r.status_code == 200, body
    assert body["model"] == {"task": "rgb_condition", "version": "20261222-2212-dinov2_probe",
                             "backbone": "vit_tiny_patch16_224"}
    assert body["heatmap_png"].startswith("data:image/png;base64,")
    assert abs(sum(p["probability"] for p in body["probabilities"]) - 1) < 1e-4
