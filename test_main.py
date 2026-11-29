from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
import flashraw

from main import (
    AboutDialog, AppSettings, QApplication, CullingWidget, CURRENT_VERSION, ImageView, QImage, QLabel, QPixmap, QSize,
    _jpeg_exif_as_meta, _parse_version_tuple, _raw_meta_as_meta, load_half_pil, load_full_pil, read_xmp_sidecar,
    write_xmp_sidecar,
)


class CullingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_about_shows_release_version_and_installed_notices(self):
        with TemporaryDirectory() as directory:
            Path(directory, "licenses").mkdir()
            with (
                patch("main.sys.frozen", True, create=True),
                patch("main.sys.executable", str(Path(directory, "Simple Raw Picker.exe"))),
            ):
                dialog = AboutDialog(None, "")
            labels = [label.text() for label in dialog.findChildren(QLabel)]
            self.assertIn(f"Version {CURRENT_VERSION}", labels)
            self.assertTrue(any("Installed license notices" in label for label in labels))
            dialog.close()

    def test_update_version_comparison_ignores_trailing_zeroes(self):
        self.assertEqual(_parse_version_tuple("1.1"), _parse_version_tuple("1.1.0.0"))
        self.assertLess(_parse_version_tuple("1.1.0"), _parse_version_tuple("1.1.1"))
        for invalid in ("", "1..1", 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _parse_version_tuple(invalid)

    def make_widget(self, workers, *, previous_session=False, suffix=".NEF"):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = temporary.name
        for number in range(4):
            photo = Path(folder) / f"{number}{suffix}"
            photo.touch()
            os.utime(photo, (number + 1, number + 1))
        if previous_session:
            (Path(folder) / "selections.json").write_text('{"selected_paths": []}', encoding="utf-8")
        with patch.object(CullingWidget, "_show_current"), patch.object(CullingWidget, "_schedule_heavy_load"):
            widget = CullingWidget(folder, AppSettings(), workers=workers)
        self.addCleanup(widget.cleanup)
        return widget

    def test_blocked_prefetch_yields_and_old_plan_is_dropped(self):
        widget = self.make_widget(workers=2)
        current, next_photo, first_full, obsolete = [p.path for p in widget.catalog.photos]
        full_started, release_full, stale_started, preview_ready, saved = (Event() for _ in range(5))
        self.addCleanup(release_full.set)

        def hold_full():
            full_started.set()
            release_full.wait()

        def load(path, kind):
            if (path, kind) == (next_photo, "half"):
                preview_ready.set()

        def save():
            saved.set()

        save._srp_metadata_save = True
        with patch.object(widget, "_worker_entry", side_effect=load):
            widget._show_current()
            widget._apply_task_plan(current, [
                (-39, (first_full, "full"), hold_full, ()),
                (-38, (obsolete, "full"), stale_started.set, ()),
            ])
            self.assertTrue(full_started.wait(2))
            # A lower-priority save can run while the second full decode waits in the queue.
            widget._post_task(20, save)
            self.assertTrue(saved.wait(2))
            widget.next_photo()
            self.assertTrue(preview_ready.wait(2))
            self.assertFalse(release_full.is_set())
            self.assertFalse(stale_started.is_set())
            release_full.set()
            with widget._task_ready:
                self.assertTrue(widget._task_ready.wait_for(
                    lambda: not widget._taskq and not widget._running_tasks, timeout=2
                ))
            self.assertFalse(stale_started.is_set())

            neighbor_done = Event()
            widget._apply_task_plan(next_photo, [
                (-39, (obsolete, "full"), neighbor_done.set, ()),
            ])
            self.assertTrue(neighbor_done.wait(2))

    def test_becoming_current_promotes_preview_without_running_it_twice(self):
        widget = self.make_widget(workers=1)
        current, next_photo, other, _ = [p.path for p in widget.catalog.photos]
        release_worker, finished = Event(), Event()
        self.addCleanup(release_worker.set)
        order = []

        def load(path, kind):
            if kind == "half":
                order.append(path)

        with patch.object(widget, "_worker_entry", side_effect=load):
            widget._post_task(-200, release_worker.wait)
            widget._enqueue_load(next_photo, "half", -50)
            widget._enqueue_load(other, "half", -100)
            widget._enqueue_load(current, "half", -110)
            widget._load_path = current
            widget.next_photo()
            widget._apply_task_plan(next_photo, [(-100, (other, "half"), widget._worker_entry, (other, "half"))])
            widget._post_task(20, finished.set)
            release_worker.set()
            self.assertTrue(finished.wait(2))
            self.assertEqual(order, [next_photo, other])

    def test_selected_navigation_and_cached_thumbnails(self):
        widget = self.make_widget(workers=1)
        self.assertIsInstance(widget._active_indices(), range)
        widget.selected_view_only = True
        self.assertEqual(widget._active_indices(), [])
        widget.catalog.photos[2].update_xmp({"selected": True})
        widget._apply_selection_change(False, True)
        indices = widget._active_indices()
        self.assertIs(widget._active_indices(), indices)
        widget._update_view_after_selection_change()
        self.assertEqual(widget.idx, 2)
        self.assertEqual(widget._current_position(indices), 0)
        widget.catalog.photos[2].update_xmp({"selected": False})
        widget._apply_selection_change(True, False)
        with patch.object(widget, "_show_toast"):
            widget._update_view_after_selection_change()
        self.assertFalse(widget.selected_view_only)

        photo = widget.catalog.photos[0]
        widget._pm_thumb_cache[photo.path, 120] = object()
        with patch.object(widget, "_enqueue") as enqueue:
            widget._enqueue_thumb(photo.path, 120, -80)
            enqueue.assert_not_called()
            widget._enqueue_thumb(photo.path, 240, -80)
            enqueue.assert_called_once()

    def test_resized_preview_cache_matches_requested_size(self):
        widget = self.make_widget(workers=1)
        _, cached, other_size, uncached = widget.catalog.photos
        rect, dpr = widget.view.contentsRect(), widget.view.devicePixelRatioF()
        size = QSize(int(rect.width() * dpr), int(rect.height() * dpr))
        different_size = QSize(size.width() + 1, size.height())
        widget._put_resized_pixmap(cached.path, size, QPixmap(10, 10))
        widget._put_resized_pixmap(other_size.path, different_size, QPixmap(10, 10))
        with (
            patch.object(widget, "_get_pil_half_cached", return_value=object()),
            patch.object(widget, "_get_pil_full_cached", return_value=object()),
            patch.object(widget, "_apply_task_plan") as apply_plan,
        ):
            widget._schedule_loading_plan_fire()
        _, plan = apply_plan.call_args.args
        self.assertEqual(
            [key for _, key, _, _ in plan],
            [(photo.path, "resized_pixmap", size.width(), size.height()) for photo in (other_size, uncached)],
        )
        with patch.object(widget, "_enqueue") as enqueue:
            widget._enqueue_build_resized_pixmap(cached.path, size, -99)
            enqueue.assert_not_called()
            widget._enqueue_build_resized_pixmap(cached.path, different_size, -99)
            enqueue.assert_called_once()

    def test_full_request_waits_for_preview_but_zoom_promotes_it(self):
        widget = self.make_widget(workers=1)
        self.assertEqual(widget._full_delay_timer.interval(), 1000)
        current = widget._current().path
        preview = Image.new("RGB", (40, 30))
        widget._put_pil_half(current, preview)
        with patch.object(widget, "_enqueue_load") as enqueue:
            self.assertFalse(widget._full_delay_timer.isActive())
            widget._on_loaded(current, "half")
            self.assertTrue(widget._full_delay_timer.isActive())
            enqueue.assert_not_called()
            with patch.object(widget, "_is_user_hot", return_value=True):
                widget._on_full_delay_fire()
            enqueue.assert_not_called()
            widget.view.zoom_requested.emit()
            self.assertFalse(widget._full_delay_timer.isActive())
            enqueue.assert_called_once_with(current, "full", -105)
            widget._on_loaded(current, "half")
            with patch.object(widget, "_is_user_hot", return_value=False):
                widget._on_full_delay_fire()
            self.assertEqual(enqueue.call_args.args, (current, "full", -90))

    def test_higher_priority_preview_preempts_and_requeues_lowest(self):
        widget = self.make_widget(workers=2)
        kept_ready, victim_ready, urgent_ready, retried = (Event() for _ in range(4))
        releases = {name: Event() for name in ("kept.CR3", "victim.CR3", "urgent.CR3")}
        tokens = {}
        attempts = []

        def decode(path, *, half, cancel):
            self.assertTrue(half)
            attempts.append(path)
            if path == "victim.CR3" and attempts.count(path) == 2:
                retried.set()
                return Image.new("RGB", (4, 4))
            tokens[path] = cancel
            {"kept.CR3": kept_ready, "victim.CR3": victim_ready, "urgent.CR3": urgent_ready}[path].set()
            for _ in range(200):
                if cancel.cancelled:
                    raise flashraw.CancelledError("Cancelled")
                if releases[path].wait(0.01):
                    break
            return Image.new("RGB", (4, 4))

        with patch("main._decode_flashraw", side_effect=decode):
            try:
                widget._enqueue_load("kept.CR3", "half", -80)
                widget._enqueue_load("victim.CR3", "half", -50)
                self.assertTrue(kept_ready.wait(2))
                self.assertTrue(victim_ready.wait(2))
                widget._enqueue_load("urgent.CR3", "half", -110)
                self.assertTrue(urgent_ready.wait(2))
                self.assertTrue(tokens["victim.CR3"].cancelled)
                self.assertFalse(tokens["kept.CR3"].cancelled)
                self.assertFalse(retried.is_set())
                releases["urgent.CR3"].set()
                self.assertTrue(retried.wait(2))
                self.assertEqual(attempts[-2:], ["urgent.CR3", "victim.CR3"])
            finally:
                for released in releases.values():
                    released.set()
                with widget._task_ready:
                    widget._task_ready.wait_for(lambda: not widget._running_tasks, timeout=2)

    def test_full_fit_ignores_late_half_pixmap(self):
        widget = self.make_widget(workers=1)
        current = widget._current().path
        preview = Image.new("RGB", (40, 30))
        full = Image.new("RGB", (160, 120))
        widget.view.set_pils(full, preview)
        self.assertIs(widget.view._pick_src_pil(), full)
        size = QSize(100, 75)
        resized = QImage(100, 75, QImage.Format_ARGB32)
        resized.fill(0xff001234)
        widget._on_resized_pixmap_ready(current, size, resized, True)
        current_pixmap = widget.view._src_pix()
        self.assertIsNotNone(current_pixmap)
        widget._on_resized_pixmap_ready(current, size, resized, False)
        self.assertIs(widget.view._src_pix(), current_pixmap)

    def test_flashraw_prefers_quarter_and_falls_back(self):
        rgba = np.zeros((4, 6, 4), dtype=np.uint8)
        with patch("main.flashraw.open") as open_raw:
            decoder = open_raw.return_value.__enter__.return_value
            decoder.decode.return_value = SimpleNamespace(array=rgba)
            preview = load_half_pil("photo.NEF")
            self.assertEqual(preview.mode, "RGB")
            self.assertEqual(preview.info["raw_preview_size"], "Quarter")
            self.assertEqual(decoder.decode.call_args.kwargs["demosaic"], "quarter-size")
            self.assertEqual(load_full_pil("photo.NEF").size, (6, 4))
            self.assertEqual(decoder.decode.call_args.kwargs["demosaic"], "bilinear")
            decoder.decode.reset_mock()
            decoder.decode.side_effect = [
                flashraw.InvalidArgumentError("quarter unsupported"), SimpleNamespace(array=rgba),
            ]
            self.assertNotIn("raw_preview_size", load_half_pil("photo.NEF").info)
            self.assertEqual([call.kwargs["demosaic"] for call in decoder.decode.call_args_list], ["quarter-size", "half-size"])
            decoder.decode.side_effect = flashraw.UnsupportedCompressionError("unsupported")
            self.assertIsNone(load_half_pil("photo.NEF"))
            self.assertIsNone(load_full_pil("photo.NEF"))

    def test_preview_plan_follows_navigation_direction(self):
        widget = self.make_widget(workers=1)
        paths = [photo.path for photo in widget.catalog.photos]
        with patch.object(widget, "_enqueue"), patch.object(widget, "_apply_task_plan") as apply:
            widget._show_current()
            widget.next_photo()
            widget._schedule_loading_plan_fire()
            forward = [key[0] for _, key, _, _ in apply.call_args.args[1] if key[1] == "half"]
            widget.next_photo()
            widget.prev_photo()
            widget._schedule_loading_plan_fire()
            backward = [key[0] for _, key, _, _ in apply.call_args.args[1] if key[1] == "half"]
        self.assertEqual(forward, [paths[i] for i in (1, 2, 3, 0)])
        self.assertEqual(backward, [paths[i] for i in (1, 0, 2, 3)])

    def test_metadata_reads_raw_properties_and_nested_exif(self):
        exif = Image.Exif()
        exif[0x010F] = "Example"
        exif[0x0110] = "Camera"
        exif[0x8769] = {0x9003: "2025:02:03 04:05:06", 0xA434: "Embedded lens"}
        widget = self.make_widget(workers=1)
        jpeg = Path(widget._current().path).with_suffix(".jpg")
        Image.new("RGB", (8, 8)).save(jpeg, exif=exif)
        jpeg_metadata = _jpeg_exif_as_meta(str(jpeg))
        self.assertEqual(jpeg_metadata["lens"], "Embedded lens")
        self.assertEqual(jpeg_metadata["dt"], "2025:02:03 04:05:06")
        with patch("main.flashraw.open") as open_raw:
            raw = open_raw.return_value.__enter__.return_value
            raw.metadata = SimpleNamespace(
                camera=SimpleNamespace(make="Example", model=None),
                lens=SimpleNamespace(model="Original RAW lens"),
                capture_time="2025-02-03 04:05:07",
                exposure=SimpleNamespace(f_number=4.0, exposure_time=0.004, iso=200, focal_length=50.0),
            )
            raw.exif_bytes = None
            raw.preview.return_value = SimpleNamespace(data=jpeg.read_bytes())
            meta = _raw_meta_as_meta("photo.CR3")
        self.assertEqual(meta["lens"], "Original RAW lens")
        self.assertEqual(meta["dt"], "2025-02-03 04:05:07")
        self.assertEqual(meta["model"], "Camera")
        self.assertEqual(meta["exp"], "1/250")

    def test_xmp_reads_once_after_cancel_and_keeps_newer_edits(self):
        widget = self.make_widget(workers=1, previous_session=True)
        picked, edited, missing, _ = widget.catalog.photos
        self.assertTrue(write_xmp_sidecar(picked.path, {"selected": True, "rating": 3}))
        self.assertTrue(write_xmp_sidecar(edited.path, {"rating": 1, "color_label": "Red", "selected": True}))
        with widget._task_ready:
            widget._load_xmp_if_needed(picked)
            widget._flush_queue()
        self.assertFalse(picked.xmp_loaded)

        with patch("main.read_xmp_sidecar", wraps=read_xmp_sidecar) as read:
            for photo in (picked, edited, missing):
                widget._load_xmp_if_needed(photo)
            with widget._task_ready:
                self.assertTrue(widget._task_ready.wait_for(
                    lambda: not widget._taskq and not widget._running_tasks, timeout=2
                ))
            edited.update_xmp({"rating": 5})
            widget.save_all_dirty_files(wait=True)
            self.app.processEvents()
            self.assertTrue(picked.selected)
            self.assertEqual(picked.rating, 3)
            self.assertEqual(edited.rating, 5)
            self.assertEqual(edited.color_label, "Red")
            self.assertTrue(edited.selected)
            self.assertEqual(read_xmp_sidecar(edited.path), {"rating": 5, "color_label": "Red", "selected": True})
            for photo in (picked, edited, missing):
                self.assertTrue(photo.xmp_loaded)
                widget._load_xmp_if_needed(photo)
            with widget._task_ready:
                self.assertFalse(any(key[1] == "xmp" for key in widget._pending_tasks))
            self.assertEqual(read.call_count, 3)

    def test_xmp_saves_preserve_edits_made_during_a_write(self):
        for first_write_succeeds in (True, False):
            with self.subTest(first_write_succeeds=first_write_succeeds):
                widget = self.make_widget(workers=1, previous_session=True)
                photo = widget.catalog.photos[0]
                self.assertTrue(write_xmp_sidecar(photo.path, {"rating": 1, "color_label": "Red", "selected": True}))
                started, release = Event(), Event()
                self.addCleanup(release.set)
                writes = []

                def write(path, fields):
                    writes.append(dict(fields))
                    if len(writes) == 1:
                        started.set()
                        if not release.wait(2) or not first_write_succeeds:
                            return False
                    return write_xmp_sidecar(path, fields)

                photo.update_xmp({"rating": 2})
                with patch("main.write_xmp_sidecar", side_effect=write):
                    widget.save_all_dirty_files()
                    self.assertTrue(started.wait(2))
                    photo.update_xmp({"color_label": ""})
                    release.set()
                    widget.save_all_dirty_files(wait=True)

                follow_up = {"color_label": ""}
                if not first_write_succeeds:
                    follow_up["rating"] = 2
                self.assertEqual(writes, [{"rating": 2}, follow_up])
                self.assertEqual(read_xmp_sidecar(photo.path), {"rating": 2, "selected": True})

    def test_zebra_reuses_coordinates_without_changing_stripes(self):
        view = ImageView()
        height, width = 270, 290
        yy, xx = np.indices((height, width))
        view._zebra_stripes(height, width)
        diagonal = view._zebra_diagonal
        for phase in (0, 0.6, 7.9, 8.0, 15.6):
            view._zebra_phase = phase
            np.testing.assert_array_equal(view._zebra_stripes(height, width), ((xx + yy + phase) % 16) < 8)
            self.assertIs(view._zebra_diagonal, diagonal)
        self.assertEqual(view._zebra_stripes(10, 20).shape, (10, 20))

    def test_embedded_thumbnail_waits_for_raw_and_preserves_orientation(self):
        widget = self.make_widget(workers=1)
        current, cached, neighbor, _ = [p.path for p in widget.catalog.photos]
        widget._load_path = current
        widget._put_pil_half(cached, Image.new("RGB", (24, 16)))
        jpeg = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (48, 24), "red").save(jpeg, format="JPEG", exif=exif)
        thumb = SimpleNamespace(data=jpeg.getvalue(), info=SimpleNamespace(orientation=1))
        with patch("main.flashraw.open") as read:
            read.return_value.__enter__.return_value.preview.return_value = thumb
            widget.view.set_loading(True)
            widget._filmstrip_loader(neighbor, 18)
            widget._filmstrip_loader(current, 18)
            with widget._task_ready:
                self.assertFalse(widget._taskq)
            widget.view.set_loading(False)
            widget._filmstrip_loader(cached, 18)
            widget._filmstrip_loader(neighbor, 18)
            with widget._task_ready:
                self.assertTrue(widget._task_ready.wait_for(
                    lambda: not widget._taskq and not widget._running_tasks, timeout=2
                ))
            self.app.processEvents()
            read.assert_called_once_with(neighbor)
            self.assertIsNotNone(widget._filmstrip_loader(cached, 18))
            pixmap = widget._filmstrip_loader(neighbor, 18)
            self.assertIsNotNone(pixmap)
            self.assertEqual((pixmap.width(), pixmap.height()), (9, 18))
            self.assertIsNone(widget._get_pil_half_cached(neighbor))

    def test_missing_embedded_thumbnail_falls_back_to_raw_once(self):
        widget = self.make_widget(workers=1)
        current, neighbor, *_ = [p.path for p in widget.catalog.photos]
        widget._load_path = current
        with (
            patch("main.flashraw.open") as read,
            patch("main._decode_flashraw", return_value=Image.new("RGB", (48, 24))) as half,
        ):
            read.return_value.__enter__.return_value.preview.return_value = None
            for _ in range(2):
                widget._filmstrip_loader(neighbor, 18)
                with widget._task_ready:
                    self.assertTrue(widget._task_ready.wait_for(
                        lambda: not widget._taskq and not widget._running_tasks, timeout=2
                    ))
                self.app.processEvents()
            read.assert_called_once_with(neighbor)
            half.assert_called_once()
            self.assertEqual(half.call_args.args, (neighbor,))
            self.assertTrue(half.call_args.kwargs["half"])
            self.assertIsNotNone(widget._filmstrip_loader(neighbor, 18))

    def test_embedded_thumbnail_uses_raw_orientation_when_jpeg_tag_is_missing(self):
        widget = self.make_widget(workers=1)
        current, missing_tag, explicit_tag, _ = [photo.path for photo in widget.catalog.photos]
        with patch("main.flashraw.open") as open_raw:
            raw = open_raw.return_value.__enter__.return_value
            for path, jpeg_orientation, expected_size in (
                (missing_tag, None, (9, 18)),
                (explicit_tag, 1, (36, 18)),
            ):
                with self.subTest(jpeg_orientation=jpeg_orientation):
                    jpeg = BytesIO()
                    exif = Image.Exif()
                    if jpeg_orientation is not None:
                        exif[274] = jpeg_orientation
                    Image.new("RGB", (48, 24)).save(jpeg, format="JPEG", exif=exif)
                    raw.preview.return_value = SimpleNamespace(
                        data=jpeg.getvalue(), info=SimpleNamespace(orientation=8)
                    )
                    widget._worker_extract_thumb(path, 18, current)
                    self.app.processEvents()
                    pixmap = widget._filmstrip_loader(path, 18)
                    self.assertIsNotNone(pixmap)
                    self.assertEqual((pixmap.width(), pixmap.height()), expected_size)

    def test_navigation_preempts_queued_jpeg_without_waiting_for_running_jpeg(self):
        widget = self.make_widget(workers=2)
        current, next_photo, busy, stale = [p.path for p in widget.catalog.photos]
        widget._load_path = current
        jpeg_started, release_jpeg, stale_started, preview_ready, second_worker_ready = (Event() for _ in range(5))
        self.addCleanup(release_jpeg.set)

        def extract(path, target_h, current_path):
            if path == busy:
                jpeg_started.set()
                release_jpeg.wait()
            else:
                stale_started.set()

        def load(path, kind):
            if (path, kind) == (next_photo, "half"):
                preview_ready.set()

        with (
            patch.object(widget, "_worker_extract_thumb", side_effect=extract),
            patch.object(widget, "_worker_entry", side_effect=load),
        ):
            widget._filmstrip_loader(busy, 18)
            self.assertTrue(jpeg_started.wait(2))
            widget._filmstrip_loader(stale, 18)
            widget._post_task(0, second_worker_ready.set)
            self.assertTrue(second_worker_ready.wait(2))
            self.assertFalse(stale_started.is_set())
            widget.next_photo()
            self.assertTrue(preview_ready.wait(2))
            release_jpeg.set()
            with widget._task_ready:
                self.assertTrue(widget._task_ready.wait_for(
                    lambda: not widget._taskq and not widget._running_tasks, timeout=2
                ))
            self.assertFalse(stale_started.is_set())


if __name__ == "__main__":
    unittest.main()
