"""End-to-end automated verification for QQPicVault (NTQQ scanner, metrics, LMDB, vectors, FastAPI, export/undo)."""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app import app, ctx  # noqa: E402
from backend.storage.database import STAGE_EMBEDDED  # noqa: E402


def make_synthetic_ntqq_dataset(base: Path) -> tuple[Path, Path]:
    """Create both NTQQ Pic tree AND Legacy QQ Image/Group2 + C2C tree under custom QQ_Files/Tencent Files."""
    qq_root = base / "QQ_Files" / "Tencent Files" / "123456789"
    pic_root = qq_root / "nt_qq" / "nt_data" / "Pic"
    ori_dir = pic_root / "2025-03" / "Ori"
    thumb_dir = pic_root / "2025-03" / "Thumb"
    ori_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    g2_dir = qq_root / "Image" / "Group2" / "0a" / "3f"
    c2c_dir = qq_root / "Image" / "C2C"
    g2_dir.mkdir(parents=True, exist_ok=True)
    c2c_dir.mkdir(parents=True, exist_ok=True)

    # 1. High-detail rich colorful image (should have high info_score & high aesthetic)
    rng = np.random.default_rng(42)
    h, w = 1200, 1600
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = ((np.sin(xx / 18.0) * 0.5 + 0.5) * 200 + rng.integers(0, 55, (h, w))).clip(0, 255)
    arr[:, :, 1] = ((np.cos(yy / 22.0) * 0.5 + 0.5) * 200 + rng.integers(0, 55, (h, w))).clip(0, 255)
    arr[:, :, 2] = ((np.sin((xx + yy) / 25.0) * 0.5 + 0.5) * 200 + rng.integers(0, 55, (h, w))).clip(0, 255)
    rich_img = Image.fromarray(arr)
    draw = ImageDraw.Draw(rich_img)
    for i in range(0, 1600, 80):
        draw.rectangle([i, (i * 3) % 1000, i + 60, (i * 3) % 1000 + 120], outline=(255, 255, 255), width=3)
    # Save extensionless JPEG (just like NTQQ!)
    rich_path = ori_dir / "aabbcc112233"
    rich_img.save(rich_path, format="JPEG", quality=92)
    # Matching Thumb that SHOULD be automatically skipped because Ori exists!
    rich_img.resize((320, 240)).save(thumb_dir / "aabbcc112233_720.jpg", format="JPEG", quality=70)

    # 2. Huge bloated low-information BMP/PNG (mostly solid white with tiny text -> high waste_score!)
    bloated = Image.new("RGB", (2560, 1440), (250, 250, 250))
    d2 = ImageDraw.Draw(bloated)
    d2.rectangle([100, 100, 260, 140], fill=(40, 40, 40))
    bloated.save(ori_dir / "bloated_blank_screenshot.bmp", format="BMP")

    # 3. Animated GIF meme (2 frames) + 2 exact duplicates (dup_count = 3 -> high_freq!)
    f1 = Image.new("RGB", (240, 240), (255, 220, 100))
    ImageDraw.Draw(f1).ellipse([40, 40, 200, 200], fill=(30, 30, 30))
    f2 = Image.new("RGB", (240, 240), (255, 180, 100))
    ImageDraw.Draw(f2).ellipse([60, 60, 180, 180], fill=(200, 30, 30))
    gif_buf = io.BytesIO()
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=150, loop=0)
    gif_bytes = gif_buf.getvalue()
    (ori_dir / "meme_gif_1.jpg").write_bytes(gif_bytes)  # Disguised as .jpg!
    (ori_dir / "meme_gif_2.gif").write_bytes(gif_bytes)
    (ori_dir / "meme_gif_3.gif").write_bytes(gif_bytes)

    # 4. Tiny junk icon (48x48)
    Image.new("RGB", (48, 48), (120, 120, 120)).save(ori_dir / "tiny_icon.png")

    # 5. Tall strip screenshot (400 x 1600)
    tall = Image.new("RGB", (400, 1600), (240, 242, 245))
    dt = ImageDraw.Draw(tall)
    for y in range(40, 1560, 90):
        dt.rounded_rectangle([30, y, 280, y + 50], radius=8, fill=(255, 255, 255), outline=(200, 200, 200))
    tall.save(ori_dir / "long_chat.png")

    # 6. Corrupted file
    (ori_dir / "broken_cache.jpg").write_bytes(b"\xff\xd8\xff\xe0CORRUPT_DATA_12345")

    # 7. Legacy QQ Image\Group2 hex-sharded image + paired `.jpg.t` thumbnail (MUST skip `.jpg.t`!)
    g2_img = Image.new("RGB", (900, 700), (40, 120, 190))
    ImageDraw.Draw(g2_img).polygon([(100, 100), (800, 200), (450, 620)], fill=(240, 200, 60))
    g2_img.save(g2_dir / "0a3f99887766.jpg", format="JPEG", quality=90)
    g2_img.resize((180, 140)).save(g2_dir / "0a3f99887766.jpg.t", format="JPEG", quality=60)

    # 8. Legacy QQ Group2 orphan `.jpg.t` (distinct image, no full image exists -> MUST keep as legacy_thumb!)
    orphan_img = Image.new("RGB", (200, 200), (180, 60, 140))
    ImageDraw.Draw(orphan_img).line([(0, 0), (200, 200), (0, 200), (200, 0)], fill=(255, 255, 255), width=8)
    orphan_img.save(g2_dir / "orphan_only_999.jpg.t", format="JPEG", quality=75)

    # 9. Cross-version exact duplicate between NTQQ Ori and Legacy Group2 (should merge and keep Ori primary!)
    shutil.copy2(rich_path, g2_dir / "cross_version_dup.jpg")

    # 10. Legacy QQ Image\C2C private chat photo (should tag source:legacy_c2c and recover rel_month from mtime!)
    c2c_img = Image.new("RGB", (1000, 800), (80, 160, 90))
    ImageDraw.Draw(c2c_img).ellipse([200, 150, 800, 650], fill=(230, 90, 80))
    c2c_img.save(c2c_dir / "friend_private_photo.jpg", format="JPEG", quality=92)

    # 11. Regression test for dedup false-positive prevention:
    # Two DIFFERENT sky/sea gradient images (different color/shape) MUST NOT merge!
    sky1 = Image.new("RGB", (600, 400), (200, 210, 220))
    ImageDraw.Draw(sky1).rectangle([0, 200, 600, 400], fill=(30, 50, 70))
    sky1.save(ori_dir / "sky_scene_1.jpg", format="JPEG", quality=85)

    sky2 = Image.new("RGB", (600, 400), (240, 180, 120))
    ImageDraw.Draw(sky2).rectangle([0, 200, 600, 400], fill=(120, 60, 40))
    sky2.save(ori_dir / "sky_scene_2.jpg", format="JPEG", quality=85)

    # 12. Genuine resized & recompressed duplicate of rich photo (MUST merge with rich_path!)
    rich_img.resize((800, 600)).save(ori_dir / "rich_resized_dup.jpg", format="JPEG", quality=75)

    return pic_root, qq_root / "Image"


def run_verification() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="qqpicvault_e2e_"))
    try:
        pic_root, legacy_img_root = make_synthetic_ntqq_dataset(tmp)
        test_proj = f"_e2e_test_{int(time.time())}"
        ctx.switch_project(test_proj)

        client = TestClient(app)

        # 1. Verify static frontend HTML served cleanly
        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "QQPicVault" in r_idx.text, "Static frontend failed to serve"
        print("[OK] Pre-built React Web UI served cleanly at /")

        # 2. Verify hardware & model status endpoints
        sys_info = client.get("/api/system/info").json()
        assert sys_info["active_project"] == test_proj
        models = client.get("/api/models").json()["models"]
        assert len(models) >= 4
        print(f"[OK] System info & {len(models)} models listed cleanly")

        # 3. Run unified Scan Pipeline across BOTH NTQQ Pic AND Legacy Image\Group2+C2C!
        r_scan = client.post("/api/pipeline/scan", json={"root_dirs": [str(pic_root), str(legacy_img_root)]})
        assert r_scan.status_code == 200, r_scan.text
        for _ in range(100):
            st = client.get("/api/jobs/current").json()
            if st["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.1)
        assert st["status"] == "done", f"Scan failed: {st}"
        assert "lanes" in st and set(st["lanes"].keys()) == {"gpu", "cpu", "download"}
        scan_res = st["result"]
        print(f"[OK] Unified NTQQ + Legacy Group2/C2C Scan finished: {scan_res}")
        # Verify BOTH NTQQ Thumb AND Legacy Group2 `.jpg.t` paired thumbs were skipped!
        assert scan_res["skipped_thumbs"] == 2, f"Expected 2 skipped thumbs (1 NTQQ + 1 Group2 .t), got {scan_res}"
        assert scan_res["newly_inserted"] == 15, f"Expected 15 files (14 valid + 1 corrupt), got {scan_res}"
        assert scan_res["corrupted"] == 1
        assert scan_res["dedup"]["duplicate_files"] == 4  # 2 GIF dups + 1 cross-version Ori/Group2 dup + 1 resized rich dup!

        # 4. Query images and verify Information Score vs Waste Score + Legacy Group2/C2C attributes!
        q_waste = client.post("/api/images/query", json={"sort_by": "waste_score", "sort_dir": "desc"}).json()
        items = q_waste["items"]
        assert len(items) == 14
        top_waste = items[0]
        assert top_waste["filename"] == "bloated_blank_screenshot.bmp", f"Expected bloated BMP top waste, got {top_waste['filename']}"
        print(f"[OK] Top space waster correctly detected: {top_waste['filename']} (info={top_waste['info_score']}, waste={top_waste['waste_score']})")

        rich = next(it for it in items if it["filename"] == "aabbcc112233")
        cross_dup = next(it for it in items if it["filename"] == "cross_version_dup.jpg")
        resized_dup = next(it for it in items if it["filename"] == "rich_resized_dup.jpg")
        sky1_item = next(it for it in items if it["filename"] == "sky_scene_1.jpg")
        sky2_item = next(it for it in items if it["filename"] == "sky_scene_2.jpg")
        assert rich["real_ext"] == ".jpg" and rich["rel_month"] == "2025-03" and rich["source_type"] == "ori"
        assert rich["dup_count"] == 3 and rich["is_primary_in_dup"] == 1
        assert cross_dup["is_primary_in_dup"] == 0 and resized_dup["is_primary_in_dup"] == 0
        assert sky1_item["dup_count"] == 1 and sky2_item["dup_count"] == 1, "Different sky scenes falsely merged!"
        print(f"[OK] Zero-snowball dedup verified: exact+resized merged (×3, Ori primary), distinct sky scenes kept separate!")

        g2_full = next(it for it in items if it["filename"] == "0a3f99887766.jpg")
        g2_orphan = next(it for it in items if it["filename"] == "orphan_only_999.jpg.t")
        c2c_photo = next(it for it in items if it["filename"] == "friend_private_photo.jpg")
        assert g2_full["source_type"] == "legacy_group2" and len(g2_full["rel_month"]) == 7
        assert g2_orphan["source_type"] == "legacy_thumb" and g2_orphan["real_ext"] == ".jpg"
        assert c2c_photo["source_type"] == "legacy_c2c" and len(c2c_photo["rel_month"]) == 7
        print(f"[OK] Legacy Group2/C2C parsed: group2={g2_full['rel_month']}, orphan_t_ext={g2_orphan['real_ext']}, c2c={c2c_photo['source_type']}")

        gif1 = next(it for it in items if it["filename"] == "meme_gif_1.jpg")
        assert gif1["real_ext"] == ".gif" and gif1["is_animated"] == 1 and gif1["dup_count"] == 3
        print(f"[OK] Disguised GIF meme detected via magic bytes: real_ext={gif1['real_ext']}, dup_count={gif1['dup_count']}")

        # Verify multi-dimensional duplicate file filter modes
        q_all_dups = client.post("/api/images/query", json={"only_duplicates": True, "sort_by": "dup_group"}).json()
        q_extra_dups = client.post("/api/images/query", json={"only_extra_duplicates": True}).json()
        q_prim = client.post("/api/images/query", json={"primary_only": True}).json()
        assert q_all_dups["total"] == 6 and q_extra_dups["total"] == 4 and q_prim["total"] == 10
        assert q_all_dups["items"][0]["is_primary_in_dup"] == 1
        print("[OK] Multi-dimensional duplicate filters (all/extra/primary + dup_group adjacent sort) verified")

        # Verify image detail API returns all duplicate siblings with directory & match_type
        rich_detail = client.get(f"/api/images/{rich['id']}").json()
        dups = rich_detail.get("duplicates") or []
        assert len(dups) == 3, f"Expected 3 duplicate siblings in detail, got {len(dups)}"
        match_types = {d["match_type"] for d in dups}
        assert "exact" in match_types and "visual" in match_types and all(d.get("directory") for d in dups)
        print(f"[OK] Image detail duplicates list verified: {len(dups)} siblings with directories & match_types={match_types}")

        # 5. Verify LMDB thumbnail & remote WebP preview endpoints
        r_thumb = client.get(f"/api/images/{rich['id']}/thumb")
        assert r_thumb.status_code == 200 and r_thumb.headers["content-type"] == "image/webp" and len(r_thumb.content) > 200
        r_prev = client.get(f"/api/images/{rich['id']}/preview")
        assert r_prev.status_code == 200 and r_prev.headers["content-type"] == "image/webp"
        print(f"[OK] LMDB thumbnail ({len(r_thumb.content)} B) & remote preview ({len(r_prev.content)} B) working")

        # 6. Verify VectorStore 1+4 local tile search + clustering + sample project endpoints
        db, _, vectors = ctx.ensure_ready()
        rng = np.random.default_rng(7)
        valid_ids = [it["id"] for it in items]
        fake_sig = rng.standard_normal((len(valid_ids), 768)).astype(np.float32)
        fake_dino = rng.standard_normal((len(valid_ids), 384)).astype(np.float32)
        fake_tiles = rng.standard_normal((len(valid_ids), 4, 384)).astype(np.float32)
        # Put a strong synthetic target signature inside tile #2 (bottom-left) of rich image
        target_sig = fake_sig[0].copy()
        target_dino = np.ones((1, 384), dtype=np.float32)
        rich_idx = valid_ids.index(rich["id"])
        fake_tiles[rich_idx, 2] = target_dino[0] * 5.0
        idxs = vectors.append_batch(valid_ids, fake_sig, fake_dino, fake_tiles)
        with db.write() as conn:
            conn.executemany(
                "UPDATE images SET embedding_idx=?, stage_flags=stage_flags | ? WHERE id=?",
                [(eidx, STAGE_EMBEDDED, iid) for iid, eidx in zip(valid_ids, idxs)],
            )
        hits = vectors.search_sample_multimodal(target_sig.reshape(1, -1), target_dino, top_k=5)
        assert hits[0]["image_id"] == rich["id"] and hits[0]["best_tile"] == 2, f"Tile MaxSim failed: {hits[0]}"
        print(f"[OK] 1+4 Local Tile MaxSim pinpointed target in quadrant #{hits[0]['best_tile']} (score={hits[0]['score']})")

        # 7. Verify Dual-Channel SFW + NSFW Export & Quarantine + 100% Undo
        with db.write() as conn:
            # Mark rich image as SFW keep, tall image as explicit NSFW keep, bloated BMP as trash
            tall_item = next(it for it in items if it["filename"] == "long_chat.png")
            conn.execute("UPDATE images SET user_status='keep', nsfw_rating='general' WHERE id=?", (rich["id"],))
            conn.execute(
                "UPDATE images SET user_status='keep', nsfw_rating='explicit', nsfw_medium='2d_anime' WHERE id=?",
                (tall_item["id"],),
            )
            conn.execute("UPDATE images SET user_status='trash' WHERE id=?", (top_waste["id"],))

        exp_sfw = tmp / "export_out"
        exp_nsfw = tmp / "export_nsfw_vault"
        r_exp = client.post(
            "/api/export/keep",
            json={
                "sfw_dir": str(exp_sfw),
                "nsfw_dir": str(exp_nsfw),
                "transfer_mode": "hardlink",
                "separate_nsfw": True,
                "write_tag_txt": True,
                "write_eagle_json": True,
            },
        )
        assert r_exp.status_code == 200, r_exp.text
        exp_data = r_exp.json()
        assert exp_data["exported_sfw"] == 1 and exp_data["exported_nsfw"] == 1
        # Verify extensionless NTQQ file was exported WITH .jpg extension fixed!
        sfw_files = list(exp_sfw.rglob("aabbcc112233.jpg"))
        assert len(sfw_files) == 1, f"Expected fixed .jpg export, found {list(exp_sfw.rglob('*'))}"
        nsfw_files = list(exp_nsfw.rglob("long_chat.png"))
        assert len(nsfw_files) == 1
        print(f"[OK] Dual-channel SFW/NSFW export passed (fixed NTQQ extension + strict NSFW isolation)")

        # Quarantine + Undo restore test
        q_dir = tmp / "quarantine"
        r_dry = client.post("/api/export/quarantine", json={"quarantine_dir": str(q_dir), "dry_run": True}).json()
        assert r_dry["would_move"] == 1
        r_mov = client.post("/api/export/quarantine", json={"quarantine_dir": str(q_dir), "dry_run": False}).json()
        assert r_mov["moved_count"] == 1
        assert not Path(top_waste["path"]).exists(), "File should have moved to quarantine"
        r_undo = client.post("/api/export/undo", json={"manifest_path": r_mov["manifest_path"]}).json()
        assert r_undo["restored"] == 1 and Path(top_waste["path"]).exists(), "Undo restore failed!"
        print("[OK] Reversible quarantine move + 100% Undo restore verified")

        # 8. Dashboard stats check & OOM auto-backoff unit test
        from backend.pipeline.ai_engine import _run_oom_safe

        mb = [8]
        calls: list[int] = []

        def fake_gpu(sub):
            calls.append(len(sub))
            if len(sub) > 2:
                raise RuntimeError("BFCArena::AllocateRawInternal Available memory of 900MB < 1888MB")
            return np.ones((len(sub), 4), dtype=np.float32)

        out_oom = _run_oom_safe(list(range(7)), lambda: mb[0], lambda v: mb.__setitem__(0, v), fake_gpu)
        assert out_oom.shape == (7, 4) and mb[0] == 2
        print(f"[OK] CUDA OOM automatic micro-batch backoff verified: {calls} -> final mb={mb[0]}")

        dash = client.get("/api/dashboard").json()
        assert dash["summary"]["total_count"] >= 7
        print("[OK] Dashboard stats endpoint verified")
        print("\n=== ALL END-TO-END CHECKS PASSED ===")
    finally:
        # Clean up test project & temp dataset
        proj_dir = ctx.project_dir
        ctx.switch_project("default")
        if proj_dir.exists() and proj_dir.name.startswith("_e2e_test_"):
            shutil.rmtree(proj_dir, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_verification()
