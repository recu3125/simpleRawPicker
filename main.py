#!/usr/bin/env python3

import os, sys, io, json, time, shutil, argparse, traceback
import urllib.request
import urllib.error
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Optional, Sequence, Tuple, Set
from datetime import datetime
from bisect import bisect_left
from heapq import heapify, heappop, heappush
import threading
from collections import OrderedDict
from contextlib import contextmanager
from html import escape as _h
import xml.etree.ElementTree as ET

try:
    import piexif
except Exception:
    piexif = None

import numpy as np
from PIL import Image, ImageQt, ImageOps
import flashraw

from PySide6.QtCore import (
    Qt,
    QSize,
    QRect,
    QRectF,
    QPoint,
    QTimer,
    QObject,
    Signal,
    Slot,
    QEvent,
    QElapsedTimer,
    QStandardPaths,
    QThread,
    QMetaObject,
    QUrl,
    Q_ARG,
)
from PySide6.QtGui import (
    QPixmap,
    QKeySequence,
    QAction,
    QPainter,
    QPen,
    QColor,
    QFontDatabase,
    QFont,
    QIcon,
    QImage,
    QPolygon,
    QPainterPath,
    QBrush,
    QShortcut,
    QDesktopServices,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QLabel, QFileDialog, QMessageBox, QFrame,
    QStatusBar, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QStackedWidget,
    QToolBar, QDialog, QFormLayout, QGridLayout, QSpinBox, QLineEdit, QDialogButtonBox,
    QSizePolicy, QGroupBox, QGraphicsDropShadowEffect, QRadioButton, QSpacerItem,
    QProgressDialog, QScrollArea
)

try:
    import psutil
except Exception:
    psutil = None


CURRENT_VERSION = "1.1.0"
MANIFEST_URL = "https://recu3125.com/simplerawpicker/manifest.json"

# Smoothed 8-bit luma measured from the reference before/after grayscale ramp.
_HDR_LUMA_LUT = (
    0, 2, 4, 6, 9, 12, 15, 18, 21, 23, 26, 28, 30, 32, 34, 35,
    37, 39, 41, 44, 47, 50, 53, 56, 58, 60, 62, 64, 65, 67, 68, 70,
    71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 82, 83, 84, 85,
    86, 87, 88, 89, 89, 90, 91, 92, 93, 93, 94, 95, 95, 96, 96, 97,
    97, 98, 98, 98, 99, 99, 100, 101, 102, 102, 103, 104, 104, 105, 105, 106,
    106, 107, 108, 109, 109, 110, 111, 111, 112, 112, 113, 113, 114, 115, 115, 116,
    116, 117, 117, 118, 118, 119, 120, 120, 121, 121, 122, 122, 123, 123, 124, 124,
    125, 125, 126, 127, 127, 128, 128, 128, 129, 129, 130, 130, 131, 131, 131, 132,
    132, 132, 133, 133, 133, 134, 134, 135, 135, 135, 135, 136, 136, 137, 138, 138,
    139, 139, 140, 140, 141, 141, 142, 142, 142, 143, 143, 144, 145, 146, 146, 147,
    147, 148, 148, 149, 149, 150, 150, 151, 152, 153, 153, 154, 155, 155, 156, 156,
    157, 157, 158, 159, 160, 160, 161, 162, 162, 163, 164, 164, 165, 166, 166, 167,
    168, 168, 169, 170, 170, 171, 172, 173, 173, 174, 175, 176, 177, 178, 179, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 191, 192, 193, 194, 195, 196,
    197, 198, 199, 200, 202, 203, 204, 205, 207, 208, 209, 211, 212, 214, 215, 217,
    218, 220, 221, 223, 225, 227, 228, 230, 232, 234, 236, 238, 240, 243, 246, 248,
)


def theme_color(path: str) -> str:
    group, key = path.split('.')
    return THEME_COLORS[group][key]


def theme_qcolor(path: str) -> QColor:
    return QColor(theme_color(path))

def _prof_enabled():
    app = QApplication.instance()
    return bool(getattr(app, "_profile_enabled", False)) if app else False

def _plog(msg: str):
    if _prof_enabled():
        print(f"[{time.perf_counter():.3f}] [{threading.current_thread().name}] {msg}")

@contextmanager
def _ptime(label: str, warn_ms: float = 16.0):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = (time.perf_counter() - t0) * 1000.0
        if _prof_enabled() and dt > warn_ms:
            print(f"[PROF] {label}: {dt:.1f} ms")

SUPPORTED_EXTS = {
    '.cr3', '.cr2', '.nef', '.arw', '.raf', '.dng', '.orf', '.rw2', '.srw', '.pef'
}
FILMSTRIP_LOAD_PRIORITY = 30


def _list_paths_by_basename(folder: str, exts: Set[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    try:
        for fn in os.listdir(folder):
            p = os.path.join(folder, fn)
            if not os.path.isfile(p):
                continue
            base, ext = os.path.splitext(fn)
            if ext.lower() in exts:
                out.setdefault(base, []).append(p)
    except Exception:
        pass
    return out


def _gather_source_presence(
    root: str, exts: Set[str], *, exclude_dirs: Optional[Set[str]] = None
) -> Set[Tuple[str, str]]:
    presence: Set[Tuple[str, str]] = set()
    exclude_abs = {os.path.abspath(d) for d in (exclude_dirs or set())}
    for dirpath, dirnames, filenames in os.walk(root):
        abs_dirpath = os.path.abspath(dirpath)
        if exclude_abs:
            dirnames[:] = [
                d
                for d in dirnames
                if os.path.abspath(os.path.join(dirpath, d)) not in exclude_abs
            ]
        if abs_dirpath in exclude_abs:
            continue
        for fn in filenames:
            base, ext = os.path.splitext(fn)
            ext_lower = ext.lower()
            if ext_lower in exts:
                presence.add((base.lower(), ext_lower))
    return presence


def detect_orphan_sync_deletions(
    root: str,
    selected_raw_paths: List[str],
    raw_output_folder_name: str,
    jpeg_output_folder_name: str,
) -> List[str]:
    selected_paths = [p for p in selected_raw_paths if os.path.isfile(p)]
    raw_out_dir = os.path.join(root, raw_output_folder_name)
    jpeg_out_dir = os.path.join(root, jpeg_output_folder_name)

    selected_raw_by_base = {
        os.path.splitext(os.path.basename(p))[0]: p for p in selected_paths
    }
    root_jpegs_by_base = _list_paths_by_basename(root, {".jpg", ".jpeg"})

    dest_raw_by_base = _list_paths_by_basename(
        raw_out_dir, SUPPORTED_EXTS.union({".xmp"})
    )
    dest_jpg_by_base = _list_paths_by_basename(
        jpeg_out_dir, {".jpg", ".jpeg"}
    )

    desired_jpg_bases = {
        base for base in selected_raw_by_base if base in root_jpegs_by_base
    }

    exclude_dirs = {raw_out_dir, jpeg_out_dir}
    raw_presence = _gather_source_presence(
        root, SUPPORTED_EXTS.union({".xmp"}), exclude_dirs=exclude_dirs
    )
    jpeg_presence = _gather_source_presence(
        root, {".jpg", ".jpeg"}, exclude_dirs=exclude_dirs
    )

    orphan_paths: List[str] = []

    for base, dst_paths in dest_raw_by_base.items():
        if base not in selected_raw_by_base:
            for dst_path in dst_paths:
                _, ext = os.path.splitext(dst_path)
                key = (base.lower(), ext.lower())
                if key not in raw_presence:
                    orphan_paths.append(dst_path)

    for base, dst_paths in dest_jpg_by_base.items():
        if base not in desired_jpg_bases:
            for dst_path in dst_paths:
                _, ext = os.path.splitext(dst_path)
                key = (base.lower(), ext.lower())
                if key not in jpeg_presence:
                    orphan_paths.append(dst_path)

    return sorted(orphan_paths)


def relocate_paths_to_temp_subfolders(
    paths: List[str],
    raw_output_dir: str,
    jpeg_output_dir: str,
) -> List[str]:
    def _unique_path(target_dir: str, filename: str) -> str:
        base, ext = os.path.splitext(filename)
        candidate = Path(target_dir) / filename
        if not candidate.exists():
            return str(candidate)
        counter = 1
        while True:
            candidate = Path(target_dir) / f"{base} ({counter}){ext}"
            if not candidate.exists():
                return str(candidate)
            counter += 1

    moved: List[str] = []
    errors: List[Tuple[str, str]] = []

    raw_abs = os.path.abspath(raw_output_dir)
    jpeg_abs = os.path.abspath(jpeg_output_dir)

    for src in paths:
        abs_src = os.path.abspath(src)
        if not os.path.exists(abs_src):
            continue

        try:
            if os.path.commonpath([abs_src, raw_abs]) == raw_abs:
                temp_dir = os.path.join(raw_abs, "temp")
            elif os.path.commonpath([abs_src, jpeg_abs]) == jpeg_abs:
                temp_dir = os.path.join(jpeg_abs, "temp")
            else:
                raise ValueError("Path is outside the export folders")

            os.makedirs(temp_dir, exist_ok=True)
            dest_path = _unique_path(temp_dir, os.path.basename(abs_src))
            shutil.move(abs_src, dest_path)
            moved.append(dest_path)
        except Exception as exc:
            errors.append((src, str(exc)))

    if errors:
        details = "\n".join(f"{p}: {err}" for p, err in errors)
        raise RuntimeError(
            "Failed to move leftover export files to the temp folder:\n" + details
        )

    return moved


_XMP_NS = "http://ns.adobe.com/xap/1.0/"
_PHOTOSHOP_NS = "http://ns.adobe.com/photoshop/1.0/"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_X_NS = "adobe:ns:meta/"

for _prefix, _uri in (
    ("x", _X_NS),
    ("rdf", _RDF_NS),
    ("xmp", _XMP_NS),
    ("photoshop", _PHOTOSHOP_NS),
):
    try:
        ET.register_namespace(_prefix, _uri)
    except ValueError:
        # Namespace may already be registered when reloading modules.
        pass

DEFAULT_HOTKEYS = OrderedDict([
    ('next', 'D, Right'),
    ('prev', 'A, Left'),
    ('toggle_select', 'Space, S'),
    ('unselect', 'X'),
    ('toggle_zebra', 'Q'),
    ('toggle_hdr', 'E'),
    ('toggle_selected_view', 'F'),
    # ('save', ''),
    ('export', 'Ctrl+S'),
    ('help', 'F1'),
    ('quit', ''),
    ('rate_1', '1'),
    ('rate_2', '2'),
    ('rate_3', '3'),
    ('rate_4', '4'),
    ('rate_5', '5'),
    ('label_red', '6'),
    ('label_yellow', '7'),
    ('label_green', '8'),
    ('label_blue', '9'),
    ('label_purple', '0'),
])

_HOTKEY_STAR_COLOR = "#f5c518"
_HOTKEY_COLOR_SWATCHES = {
    'label_red': ("Red", "#ff5f5f"),
    'label_yellow': ("Yellow", "#f6d354"),
    'label_green': ("Green", "#7dd57d"),
    'label_blue': ("Blue", "#6aa5ff"),
    'label_purple': ("Purple", "#c98dff"),
}


THEME_COLORS = {
    'bg': {
        'base': '#36363a',
        'surface': '#3f3f44',
        'elevated': '#49494f',
        'photo': '#808080',
    },
    'border': {
        'default': '#5c5c63',
    },
    'text': {
        'primary': '#f1f1f3',
        'secondary': '#cbcbcf',
        'tertiary': '#a0a0a6',
        'on_accent': '#f7f7f9',
    },
    'accent': {
        'super': '#41E27F',
        'primary': '#39a96b',
        'hover': '#49bd7d',
        'active': '#2f8d59',
        'muted': '#1a3425',
    },
    'badge': {
        'text': '#dedee2',
    },
    'scrollbar': {
        'track': '#2f2f33',
        'thumb': '#4a4a50',
        'thumb_hover': '#55555c',
        'thumb_active': '#606068',
    },
}


def _styled_hotkey_label(action: str, fallback_text: str) -> Tuple[str, bool]:
    if action.startswith('rate_') and action[-1].isdigit():
        rating = action[-1]
        return f"{rating}<span style=\"color:{_HOTKEY_STAR_COLOR};\">★</span> Rating:", True

    swatch = _HOTKEY_COLOR_SWATCHES.get(action)
    if swatch is not None:
        color_name, color_value = swatch
        return (
            f"Label {color_name}<span style=\"color:{color_value};\">●</span>:",
            True,
        )

    return fallback_text, False

_XMP_GLOBAL_LOCK = threading.Lock()
class HotkeyDialog(QDialog):
    def __init__(self, parent: QWidget, hotkeys: Dict[str, str]):
        super().__init__(parent)
        self.setObjectName("HotkeyDialog")
        self.setWindowTitle("Quick Start Guide")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setMinimumHeight(520)
        self.setMaximumHeight(640)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.hotkeys = hotkeys

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 24)
        layout.setSpacing(18)

        title = QLabel("Welcome to Simple Raw Picker", self)
        title.setObjectName("DialogTitle")
        title.setAlignment(Qt.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        subtitle = QLabel(
            "Start by opening a folder of RAW files. These quick tips show how to review, pick, and export efficiently.",
            self,
        )
        subtitle.setObjectName("DialogSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addSpacing(6)

        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(scroll_area, 1)

        content_widget = QWidget(scroll_area)
        scroll_area.setWidget(content_widget)

        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(14)

        content_layout.addWidget(self._create_step_card(
            "1. Prepare your shoot folder",
            self._build_prepare_folder_text(),
        ))

        content_layout.addWidget(self._create_step_card(
            "2. Choose a folder on the start screen",
            "<p>On launch you'll see the welcome screen. Click <b>Select Folder to Start</b> or pick from the recent list to jump back in.</p>",
        ))

        content_layout.addWidget(self._create_step_card(
            "3. Review and cull",
            self._build_review_text(),
        ))

        content_layout.addWidget(self._create_step_card(
            "4. Export your picks",
            self._build_export_text(),
        ))

        content_layout.addStretch(1)

        content_layout.addWidget(self._create_step_card(
            "",
            "Shortcuts can be viewed and customized in Settings."
        ))

        footer = QLabel("Press F1 any time to reopen this guide.", self)
        footer.setObjectName("DialogFooter")
        footer.setAlignment(Qt.AlignCenter)
        footer.setWordWrap(True)
        layout.addWidget(footer)

        button_row = QHBoxLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.setSpacing(12)
        button_row.addStretch(1)

        close_btn = QPushButton("Let's start", self)
        close_btn.setObjectName("DialogPrimaryButton")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.setDefault(True)
        close_btn.clicked.connect(self.accept)
        button_row.addWidget(close_btn, 0, Qt.AlignRight)

        layout.addLayout(button_row)

        self.setStyleSheet(f"""
            QDialog#HotkeyDialog {{
                background-color: {theme_color('bg.base')};
                border: none
            }}
            QLabel#DialogTitle {{
                font-size: 18pt;
                font-weight: 700;
                color: {theme_color('text.primary')};
            }}
            QLabel#DialogSubtitle {{
                font-size: 11pt;
                color: {theme_color('text.secondary')};
            }}
            QLabel#DialogFooter {{
                color: {theme_color('text.tertiary')};
                font-size: 9.5pt;
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollArea > QWidget > QWidget {{
                background: transparent;
            }}
            QScrollBar:vertical {{
                background-color: {theme_color('scrollbar.track')};
                width: 12px;
                margin: 6px 0 6px 4px;
                border-radius: 6px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {theme_color('scrollbar.thumb')};
                min-height: 40px;
                border-radius: 6px;
            }}
            QScrollBar::handle:vertical:hover {{
                background-color: {theme_color('scrollbar.thumb_hover')};
            }}
            QScrollBar::handle:vertical:pressed {{
                background-color: {theme_color('scrollbar.thumb_active')};
            }}
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {{
                background: none;
                height: 0px;
            }}
            QWidget#SectionCard {{
                background-color: {theme_color('bg.surface')};
                border-radius: 14px;
                border: 1px solid {theme_color('border.default')};
            }}
            QLabel#SectionHeading {{
                font-size: 11pt;
                font-weight: 600;
                color: {theme_color('accent.primary')};
            }}
            QLabel#ShortcutDescription {{
                color: {theme_color('text.secondary')};
                font-size: 10.5pt;
            }}
            QLabel#ShortcutKey {{
                font-size: 10.5pt;
                color: {theme_color('text.secondary')};
            }}
            QPushButton#DialogPrimaryButton {{
                background-color: {theme_color('accent.primary')};
                color: {theme_color('text.on_accent')};
                font-weight: 600;
                border-radius: 9px;
                padding: 8px 20px;
            }}
            QPushButton#DialogPrimaryButton:hover {{
                background-color: {theme_color('accent.hover')};
            }}
            QPushButton#DialogPrimaryButton:pressed {{
                background-color: {theme_color('accent.active')};
            }}
        """)

    def _create_step_card(self, heading: str, body_html: str) -> QWidget:
        card = QWidget(self)
        card.setObjectName("SectionCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        if(heading!=""):
            heading_lbl = QLabel(heading, card)
            heading_lbl.setObjectName("SectionHeading")
            heading_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            layout.addWidget(heading_lbl)

        if(body_html!=""):
            body_lbl = QLabel(card)
            body_lbl.setObjectName("ShortcutDescription")
            body_lbl.setTextFormat(Qt.RichText)
            body_lbl.setWordWrap(True)
            body_lbl.setText(body_html)
            layout.addWidget(body_lbl)

        return card

    def _build_prepare_folder_text(self) -> str:
        raw_exts = ", ".join(sorted(ext.upper() for ext in SUPPORTED_EXTS))
        return (
            "<ul style='margin:0; padding-left:18px;'>"
            f"<li>Simple Raw Picker recognizes RAW files with these extensions: {_h(raw_exts)}.</li>"
            "<li>Store the photos directly in the folder you open—subfolders aren't scanned.</li>"
            "<li>Keep any matching JPEG next to the RAW file to have it copied alongside during export.</li>"
            "<li>Ratings, color labels, and picks are written to XMP sidecars.</li>"
            "</ul>"
        )

    def _build_review_text(self) -> str:
        return (
            "<ul style='margin:0; padding-left:18px;'>"
            "<li>Use the arrow keys to move through the roll and press <b>Space</b> to toggle a pick.</li>"
            "<li>Scroll or drag to zoom in for detail checks.</li>"
            "<li>Press <b>F</b> to show only the photos you've picked.</li>"
            "<li>Toggle the zebra/histogram overlay with <b>Q</b> and the Faux HDR preview with <b>E</b>.</li>"
            "<li>Apply star ratings (1–5) and color labels (6–0); they're saved straight into the XMP.</li>"
            "</ul>"
        )

    def _build_export_text(self) -> str:
        return (
            "<ul style='margin:0; padding-left:18px;'>"
            "<li>Hit <b>Complete</b> on the toolbar to export the photos you've picked.</li>"
            "<li>Your RAW selections are copied to <code>_selected_raw</code> together with their XMP.</li>"
            "<li>If a JPEG shares the same name, it's copied to <code>_selected_jpeg</code> automatically.</li>"
            "</ul>"
        )


def _try_parse_xmp(path: str) -> Optional[ET.ElementTree]:
    try:
        return ET.parse(path)
    except FileNotFoundError:
        return None
    except ET.ParseError:
        return None
    except Exception as exc:
        print(f"Warning: Unexpected error parsing XMP {os.path.basename(path)}: {exc}")
        return None


def _create_xmp_tree() -> Tuple[ET.ElementTree, ET.Element]:
    root = ET.Element(f'{{{_X_NS}}}xmpmeta')
    rdf = ET.SubElement(root, f'{{{_RDF_NS}}}RDF')
    desc = ET.SubElement(rdf, f'{{{_RDF_NS}}}Description')
    desc.set(f'{{{_RDF_NS}}}about', '')
    return ET.ElementTree(root), desc


def _ensure_xmp_description(root: ET.Element) -> ET.Element:
    rdf = root.find(f'{{{_RDF_NS}}}RDF')
    if rdf is None:
        rdf = ET.SubElement(root, f'{{{_RDF_NS}}}RDF')
    desc = rdf.find(f'{{{_RDF_NS}}}Description')
    if desc is None:
        desc = ET.SubElement(rdf, f'{{{_RDF_NS}}}Description')
        desc.set(f'{{{_RDF_NS}}}about', '')
    return desc


def _locate_xmp_description(root: Optional[ET.Element]) -> Optional[ET.Element]:
    if root is None:
        return None
    if root.tag == f'{{{_X_NS}}}xmpmeta':
        rdf = root.find(f'{{{_RDF_NS}}}RDF')
        if rdf is not None:
            desc = rdf.find(f'{{{_RDF_NS}}}Description')
            if desc is not None:
                return desc
    for desc in root.findall(f'.//{{{_RDF_NS}}}Description'):
        return desc
    return None


def _prepare_xmp_tree_for_write(xmp_path: str) -> Tuple[ET.ElementTree, ET.Element]:
    tree = _try_parse_xmp(xmp_path)
    if tree is not None:
        root = tree.getroot()
        if root.tag == f'{{{_X_NS}}}xmpmeta':
            return tree, _ensure_xmp_description(root)
    return _create_xmp_tree()


def read_xmp_sidecar(path: str) -> Dict:
    """Reads rating, label, and pick status from an XMP sidecar file."""
    xmp_path = os.path.splitext(path)[0] + '.xmp'

    with _XMP_GLOBAL_LOCK:
        try:
            if not os.path.exists(xmp_path) or os.path.getsize(xmp_path) == 0:
                return {}
        except FileNotFoundError:
            return {}

        tree = _try_parse_xmp(xmp_path)
        if tree is None:
            return {}

        desc = _locate_xmp_description(tree.getroot())
        if desc is None:
            return {}

        data: Dict[str, object] = {}
        rating_val = desc.get(f'{{{_XMP_NS}}}Rating')
        if rating_val:
            try:
                data['rating'] = int(rating_val)
            except ValueError:
                pass

        label_val = desc.get(f'{{{_XMP_NS}}}Label')
        if label_val:
            data['color_label'] = label_val

        urgency_val = desc.get(f'{{{_PHOTOSHOP_NS}}}Urgency')
        if urgency_val is not None:
            try:
                data['selected'] = int(urgency_val) == 1
            except ValueError:
                data['selected'] = urgency_val == '1'

        return data


def write_xmp_sidecar(path: str, data: Dict):
    """Writes rating, label, or pick status to an XMP sidecar file."""
    xmp_path = os.path.splitext(path)[0] + '.xmp'

    with _XMP_GLOBAL_LOCK:
        try:
            tree, desc = _prepare_xmp_tree_for_write(xmp_path)

            if 'rating' in data and data['rating'] is not None:
                rating_val = int(data['rating'])
                key = f'{{{_XMP_NS}}}Rating'
                if rating_val <= 0:
                    if key in desc.attrib:
                        desc.attrib.pop(key, None)
                else:
                    desc.set(key, str(rating_val))

            if 'color_label' in data:
                key = f'{{{_XMP_NS}}}Label'
                label_val = data['color_label']
                if label_val:
                    desc.set(key, str(label_val))
                else:
                    desc.attrib.pop(key, None)

            if 'selected' in data and data['selected'] is not None:
                key = f'{{{_PHOTOSHOP_NS}}}Urgency'
                desc.set(key, '1' if bool(data['selected']) else '0')

            tree.write(xmp_path, encoding='utf-8', xml_declaration=True)
            return True

        except Exception as e:
            print(f"Error writing XMP for {os.path.basename(path)}: {e}")
            return False

    return True


def _decode_bytes(value: bytes) -> str:
    for encoding in ('utf-8', 'latin-1'):
        try:
            return value.decode(encoding).rstrip('\x00')
        except Exception:
            continue
    return value.decode('utf-8', 'ignore').rstrip('\x00')


def _rational_to_float(value) -> Optional[float]:
    try:
        num, den = value
        if den:
            return float(num) / float(den)
    except Exception:
        return None
    return None


def _rational_to_fraction(value) -> Optional[str]:
    try:
        num, den = value
        if den == 0:
            return None
        if num == 0:
            return '0'
        if num >= den:
            return f"{float(num) / float(den):g}"
        return f"{num}/{den}"
    except Exception:
        return None


def _piexif_value_to_string(value) -> str:
    if isinstance(value, bytes):
        return _decode_bytes(value)
    if isinstance(value, tuple):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            fraction = _rational_to_fraction(value)
            if fraction:
                return fraction
        if value and all(isinstance(v, tuple) and len(v) == 2 for v in value):
            parts = []
            for part in value:
                fval = _rational_to_float(part)
                if fval is not None:
                    parts.append(f"{fval:g}")
            if parts:
                return ", ".join(parts)
    return str(value)


def _piexif_read_meta_text(path: str) -> Dict[str, str]:
    if piexif is None:
        return {}

    try:
        exif_dict = piexif.load(path)
    except Exception:
        return {}

    def gp(*candidates, formatter=None) -> str:
        for ifd_name, tag in candidates:
            section = exif_dict.get(ifd_name)
            if not section:
                continue
            value = section.get(tag)
            if value is None:
                continue
            if formatter:
                result = formatter(value)
            else:
                result = _piexif_value_to_string(value)
            if result:
                return result
        return ""

    def _format_fnumber(value) -> str:
        fval = _rational_to_float(value)
        return f"{fval:.1f}" if fval else ""

    def _format_exposure(value) -> str:
        fraction = _rational_to_fraction(value)
        if fraction:
            return fraction
        fval = _rational_to_float(value)
        return f"{fval:g}" if fval else ""

    def _format_iso(value) -> str:
        if isinstance(value, (tuple, list)) and value:
            value = value[0]
        if isinstance(value, (bytes, bytearray)):
            return _decode_bytes(value)
        try:
            return str(int(value))
        except Exception:
            return str(value)

    def _format_focal(value) -> str:
        fval = _rational_to_float(value)
        if fval is None:
            return ""
        return f"{fval:g}mm"

    meta: Dict[str, str] = {}
    meta['make'] = gp(('0th', piexif.ImageIFD.Make))
    meta['model'] = gp(('0th', piexif.ImageIFD.Model))
    meta['lens'] = gp(
        ('Exif', piexif.ExifIFD.LensModel),
        ('Exif', piexif.ExifIFD.LensMake),
    )
    meta['fnumber_text'] = gp(('Exif', piexif.ExifIFD.FNumber), formatter=_format_fnumber)
    meta['exp_text'] = gp(('Exif', piexif.ExifIFD.ExposureTime), formatter=_format_exposure)
    meta['iso'] = gp(('Exif', piexif.ExifIFD.ISOSpeedRatings), formatter=_format_iso)
    meta['fl'] = gp(('Exif', piexif.ExifIFD.FocalLength), formatter=_format_focal)
    meta['dt'] = gp(
        ('Exif', piexif.ExifIFD.DateTimeOriginal),
        ('0th', piexif.ImageIFD.DateTime),
    )

    return {k: v for k, v in meta.items() if v}


def read_exif_datetime(path: str, st: Optional[os.stat_result] = None) -> Optional[datetime]:
    try:
        st = st or os.stat(path)
        ts = getattr(st, 'st_mtime_ns', None)
        if ts is not None:
            return datetime.fromtimestamp(ts / 1e9)
        return datetime.fromtimestamp(st.st_mtime)
    except Exception:
        return None

def _pow2(x):
    try:
        return 2.0 ** float(x)
    except (ValueError, TypeError):
        return None

def _ratarr_to_tuple(v):
    try:
        return tuple(float(x) for x in v)
    except Exception:
        try:
            return tuple(x.numerator / x.denominator for x in v)
        except Exception:
            return None

def _exif_to_meta(exif, meta: Dict[str, str]):
    try:
        details = exif.get_ifd(0x8769)
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        details = {}

    def get(tagid):
        return details.get(tagid, exif.get(tagid))
    def updf(key, val):
        if val is None: return
        if not meta.get(key): meta[key] = val

    TAG = {
        'Make': 271, 'Model': 272,
        'LensModel': 0xA434, 'LensInfo': 0xA432,
        'FNumber': 0x829D, 'ExposureTime': 0x829A,
        'ShutterSpeedValue': 0x9201, 'ApertureValue': 0x9202,
        'ISOSpeedRatings': 0x8827, 'PhotographicSensitivity': 0x8833,
        'FocalLength': 0x920A,
        'DateTimeOriginal': 0x9003, 'DateTimeDigitized': 0x9004, 'DateTime': 0x0132,
        'SubSecTimeOriginal': 0x9291,'SubSecTimeDigitized': 0x9292,'SubSecTime': 0x9290,
    }

    updf('make',  get(TAG['Make'])  and str(get(TAG['Make'])))
    updf('model', get(TAG['Model']) and str(get(TAG['Model'])))

    lens_model = get(TAG['LensModel'])
    if lens_model:
        updf('lens', str(lens_model))
    else:
        li = get(TAG['LensInfo'])
        li = _ratarr_to_tuple(li) if li is not None else None
        if li and len(li) >= 4:
            fl_min, fl_max, f_at_min, f_at_max = li[:4]
            if abs(fl_min - fl_max) < 1e-3:
                updf('lens', f"{fl_min:g}mm f/{f_at_min:.1f}")
            else:
                updf('lens', f"{fl_min:g}-{fl_max:g}mm f/{min(f_at_min, f_at_max):.1f}")

    fno = get(TAG['FNumber'])
    if fno is not None:
        try:
            f = float(fno) if isinstance(fno, (int, float)) else fno.numerator / fno.denominator
            updf('fnumber', f"{f:.1f}")
        except Exception:
            pass
    if not meta.get('fnumber'):
        av = get(TAG['ApertureValue'])
        try:
            avf = float(av) if isinstance(av, (int, float)) else av.numerator / av.denominator
            f = _pow2(avf / 2.0)
            if f is not None:
                updf('fnumber', f"{f:.1f}")
        except Exception:
            pass

    exp = get(TAG['ExposureTime'])
    if exp is not None:
        try:
            e = float(exp) if isinstance(exp, (int, float)) else exp.numerator / exp.denominator
            if e >= 1:
                s = f"{e:.3f}".rstrip('0').rstrip('.')
            else:
                denom = int(round(1.0 / e)) if e > 0 else None
                s = f"1/{denom}" if denom else f"{e:.4f}".rstrip('0').rstrip('.')
            updf('exp', s)
        except Exception:
            pass
    if not meta.get('exp'):
        tv = get(TAG['ShutterSpeedValue'])
        try:
            tvf = float(tv) if isinstance(tv, (int, float)) else tv.numerator / tv.denominator
            t = _pow2(-tvf)
            if t is not None:
                if t >= 1:
                    s = f"{t:.3f}".rstrip('0').rstrip('.')
                else:
                    denom = int(round(1.0 / t)) if t > 0 else None
                    s = f"1/{denom}" if denom else f"{t:.4f}".rstrip('0').rstrip('.')
                updf('exp', s)
        except Exception:
            pass

    iso = get(TAG['PhotographicSensitivity']) or get(TAG['ISOSpeedRatings'])
    if iso is not None:
        updf('iso', str(iso))

    fl = get(TAG['FocalLength'])
    if fl is not None:
        try:
            val = float(fl) if isinstance(fl, (int, float)) else fl.numerator / fl.denominator
            updf('fl', f"{val:g}mm")
        except Exception:
            pass

    base = get(TAG['DateTimeOriginal']) or get(TAG['DateTimeDigitized']) or get(TAG['DateTime'])
    sub  = get(TAG['SubSecTimeOriginal']) or get(TAG['SubSecTimeDigitized']) or get(TAG['SubSecTime'])
    if base and not meta.get('dt'):
        base_s = str(base)
        if sub:
            ssub = ''.join(ch for ch in str(sub) if ch.isdigit())[:6]
            if ssub:
                try:
                    dt = datetime.strptime(base_s, '%Y:%m:%d %H:%M:%S')
                    dt = dt.replace(microsecond=int((ssub + '000000')[:6]))
                    updf('dt', dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3])
                except Exception:
                    updf('dt', base_s)
        else:
            updf('dt', base_s)

def _open_jpeg_transposed(path: str) -> Image.Image:
    img = Image.open(path); img.load()
    try: img = ImageOps.exif_transpose(img)
    except Exception: pass
    return img

def _decode_flashraw(path: str, half: bool, cancel=None) -> Optional[Image.Image]:
    try:
        with flashraw.open(path) as raw:
            options = dict(
                output='rgba8', backend='simd', threads=4, cancel=cancel,
                white_balance='as-shot', tone='linear', corruption_policy='strict',
            )
            demosaic = 'quarter-size' if half else 'bilinear'
            try:
                frame = raw.decode(demosaic=demosaic, **options)
            except flashraw.InvalidArgumentError:
                if not half:
                    raise
                demosaic = 'half-size'
                frame = raw.decode(demosaic=demosaic, **options)
            image = Image.fromarray(frame.array).convert('RGB')
            if demosaic == 'quarter-size':
                image.info['raw_preview_size'] = 'Quarter'
            return image
    except flashraw.CancelledError:
        raise
    except (flashraw.FlashRawError, OSError) as error:
        _plog(f"FlashRaw could not decode {os.path.basename(path)}: {error}")
        return None


def load_half_pil(path: str) -> Optional[Image.Image]:
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in {'.jpg', '.jpeg'}:
            pil = _open_jpeg_transposed(path)
            if max(pil.size) > 2400:
                w, h = pil.size
                pil = pil.resize((max(1,w//2), max(1,h//2)), Image.BILINEAR)
            return pil
        return _decode_flashraw(path, half=True)
    except Exception:
        return None

def load_full_pil(path: str) -> Optional[Image.Image]:
    ext = os.path.splitext(path)[1]
    try:
        if ext.lower() in {'.jpg', '.jpeg'}:
            return _open_jpeg_transposed(path)
        return _decode_flashraw(path, half=False)
    except Exception:
        return None

def _estimate_pil_bytes(pil: Optional[Image.Image]) -> int:
    if pil is None:
        return 0
    try:
        w, h = pil.size
    except Exception:
        return 0
    if w <= 0 or h <= 0:
        return 0
    try:
        bands = len(pil.getbands())
    except Exception:
        bands = 3
    bands = max(1, bands)
    return int(w * h * bands)

def _jpeg_exif_as_meta(path: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    with Image.open(path) as img:
        _exif_to_meta(img.getexif(), meta)
    return meta

def _piexif_fallback_meta(path: str) -> Dict[str, str]:
    meta = _piexif_read_meta_text(path)
    if not meta:
        return {}
    # Normalize keys to align with UI expectations.
    if 'fnumber' not in meta and 'fnumber_text' in meta:
        try:
            meta['fnumber'] = f"{float(meta['fnumber_text']):.1f}"
        except Exception:
            pass
    return meta

def _raw_meta_as_meta(path: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    fields = ('make', 'model', 'lens', 'fnumber', 'exp', 'iso', 'fl', 'dt')
    try:
        with flashraw.open(path) as raw:
            metadata = raw.metadata
            exposure = metadata.exposure
            values = {
                0x010F: getattr(metadata.camera, 'make', None),
                0x0110: getattr(metadata.camera, 'model', None),
                0xA434: getattr(metadata.lens, 'model', None), 0x9003: metadata.capture_time,
                0x829D: getattr(exposure, 'f_number', None), 0x829A: getattr(exposure, 'exposure_time', None),
                0x8827: getattr(exposure, 'iso', None), 0x920A: getattr(exposure, 'focal_length', None),
            }
            _exif_to_meta({tag: value for tag, value in values.items() if value}, meta)
            if any(not meta.get(field) for field in fields):
                if exif_bytes := raw.exif_bytes:
                    exif = Image.Exif()
                    exif.load(b"Exif\x00\x00" + exif_bytes)
                    _exif_to_meta(exif, meta)
                if any(not meta.get(field) for field in fields):
                    preview = raw.preview()
                    if preview is not None and preview.data:
                        with Image.open(io.BytesIO(preview.data)) as embedded:
                            _exif_to_meta(embedded.getexif(), meta)
    except (flashraw.FlashRawError, OSError, ValueError, AttributeError, TypeError, Image.DecompressionBombError):
        pass
    if all(meta.get(k) for k in fields):
        return meta
    ext = _piexif_fallback_meta(path)
    for k in ('make','model','lens','iso','fl','dt'):
        if not meta.get(k) and ext.get(k):
            meta[k] = ext[k]
    if ext.get('fnumber_text'):
        meta['fnumber_text'] = ext['fnumber_text']
    if ext.get('exp_text'):
        meta['exp_text'] = ext['exp_text']
    return meta

@dataclass
class Photo:
    path: str
    timestamp: datetime
    filesize: int
    selected: bool = False
    rating: int = 0
    color_label: str = ""
    
    xmp_loaded: bool = False
    xmp_field_versions: Dict[str, int] = field(default_factory=dict, repr=False, compare=False)
    version: int = 0
    saved_version: int = 0
    saving_version: Optional[int] = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def update_xmp(self, data: Dict):
        """Track edits separately so a save cannot overwrite untouched XMP fields."""
        with self.lock:
            for name in ('rating', 'color_label', 'selected'):
                if name in data and (not self.xmp_loaded or getattr(self, name) != data[name]):
                    self.version += 1
                    self.xmp_field_versions[name] = self.version
                    setattr(self, name, data[name])

class Catalog:
    def __init__(self, root: str):
        self.root = root
        self.photos: List[Photo] = []
        self._index()

    def _iter_files(self):
        try:
            with os.scandir(self.root) as it:
                for entry in it:
                    try:
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in SUPPORTED_EXTS:
                        yield entry
        except FileNotFoundError:
            print(f"Warning: Directory not found: {self.root}")
            return

    @staticmethod
    def _entry_to_item(entry) -> Optional[Tuple[datetime, str, int]]:
        path = entry.path
        try:
            st = entry.stat(follow_symlinks=False)
        except Exception:
            st = None
        dt = read_exif_datetime(path, st)
        if not dt:
            return None
        try:
            sz = st.st_size if st is not None else os.path.getsize(path)
        except Exception:
            sz = 0
        return dt, path, sz

    def _index(self):
        app = QApplication.instance()
        progress = None
        items: List[Tuple[datetime, str, int]] = []

        def _create_progress_dialog(total: int = 0) -> QProgressDialog:
            parent = app.activeWindow() if app else None
            dlg = QProgressDialog("Indexing photos…", "", 0, total, parent)
            dlg.setCancelButton(None)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            return dlg

        if app:
            progress = _create_progress_dialog()
            progress.setRange(0, 0)
            progress.setValue(0)
            progress.show()
            QApplication.processEvents()

        total = 0
        for total, _ in enumerate(self._iter_files(), start=1):
            if progress and progress.maximum() == 0:
                progress.setLabelText(f"Indexing photos… ({total} files found)")
                if total % 25 == 0:
                    QApplication.processEvents()

        if total == 0:
            if progress:
                progress.setRange(0, 1)
                progress.setValue(1)
                QApplication.processEvents()
                progress.close()
            self.photos = []
            return

        if progress:
            progress.setRange(0, total)
            progress.setValue(0)
            QApplication.processEvents()

        processed = 0
        for entry in self._iter_files():
            item = self._entry_to_item(entry)
            if item is not None:
                items.append(item)
            processed += 1
            if progress:
                if progress.maximum() != total:
                    progress.setRange(0, total)
                progress.setValue(processed)
                if processed % 25 == 0 or processed == total:
                    QApplication.processEvents()

        items.sort(key=lambda x: x[0])

        if progress:
            progress.close()

        self.photos = [Photo(path=p, timestamp=dt, filesize=sz) for dt, p, sz in items]

    def total_photos(self) -> int:
        return len(self.photos)

class ImageView(QLabel):
    zoom_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setText("Loading…")
        self._rendered_pixmap: Optional[QPixmap] = None
        self._rendered_full = False
        self._pm_rect: QRect = QRect()
        self.loading: bool = False
        self._selected: bool = False
        self._mode: str = 'fit'
        self._zoom: float = 1.0
        self._top_left: QPoint = QPoint(0, 0)
        self._dragging: bool = False
        self._drag_start: Optional[QPoint] = None
        self._top_left_start: Optional[QPoint] = None
        self._pil_full: Optional[Image.Image] = None
        self.show_zebra: bool = False
        self.show_hdr: bool = False
        self._wheel_queue: int = 0
        self._wheel_pos: Optional[QPoint] = None
        self._zebra_phase: int = 0
        self._zebra_elapsed = QElapsedTimer()
        self._zebra_speed_px_s = 20.0
        self._zebra_timer: QTimer = QTimer(self)
        self._zebra_timer.setTimerType(Qt.PreciseTimer)
        self._zebra_timer.setInterval(60)
        self._zebra_timer.timeout.connect(self._advance_zebra_phase)
        self._hist_cache: Optional[np.ndarray] = None
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self._overlay_cache: Optional[Dict] = None
        self._zebra_diagonal: Optional[np.ndarray] = None
        self._pil_half: Optional[Image.Image] = None
        self._pil_base: Optional[Image.Image] = None

    def set_rendered_pixmap(self, pixmap: Optional[QPixmap], full: bool = False):
        self._rendered_pixmap = pixmap
        self._rendered_full = full
        if pixmap and not pixmap.isNull():
            area = self.contentsRect()
            dpr = self.devicePixelRatioF()
            pm_w = pixmap.width() / dpr
            pm_h = pixmap.height() / dpr
            
            x = area.x() + (area.width() - pm_w) // 2
            y = area.y() + (area.height() - pm_h) // 2
            self._pm_rect = QRect(int(x), int(y), int(pm_w), int(pm_h))
        else:
            self._pm_rect = QRect()
        
        self.update()

    def set_pils(self, pil_full: Optional[Image.Image], pil_half: Optional[Image.Image]):
        old_base = self._pil_base
        old_base_size = old_base.size if old_base else None

        self._pil_full = pil_full
        self._pil_half = pil_half
        self._pil_base = pil_full or pil_half
        new_base = self._pil_base
        new_base_size = new_base.size if new_base else None

        if self._mode == 'zoom' and old_base_size and new_base_size and old_base_size != new_base_size:
            old_w, old_h = old_base_size
            if abs(self._zoom) > 1e-6 and old_w > 0:
                view_center = self.rect().center()
                
                img_point_x = (view_center.x() - self._top_left.x()) / self._zoom
                img_point_y = (view_center.y() - self._top_left.y()) / self._zoom

                new_w, new_h = new_base_size
                scale_factor = new_w / old_w

                new_img_point_x = img_point_x * scale_factor
                new_img_point_y = img_point_y * scale_factor

                new_zoom = self._zoom / scale_factor

                new_top_left_x = view_center.x() - new_img_point_x * new_zoom
                new_top_left_y = view_center.y() - new_img_point_y * new_zoom

                self._zoom = new_zoom
                self._top_left = QPoint(int(round(new_top_left_x)), int(round(new_top_left_y)))

        self._hist_cache = None
        self._overlay_cache = None

    def _advance_zebra_phase(self):
        dt_ms = self._zebra_elapsed.restart()
        dt = max(0.0, dt_ms / 1000.0)
        period = max(8, int(getattr(self, "zebra_period", 16)))

        self._zebra_phase = (self._zebra_phase + self._zebra_speed_px_s * dt) % period
        self.update()

    def _src_pix(self) -> Optional[QPixmap]:
        return self._rendered_pixmap

    def _src_pil(self) -> Optional[Image.Image]:
        return self._pil_full

    def _pick_src_pil(self) -> Optional[Image.Image]:
        if self._mode == 'zoom' or self._fit_uses_full():
            return self._pil_full or self._pil_half
        return self._pil_half or self._pil_full

    def _fit_uses_full(self) -> bool:
        return self._pil_full is not None

    def _displayed_source(self) -> Optional[Image.Image]:
        if self._rendered_pixmap and not self.show_hdr:
            return self._pil_full if self._rendered_full else self._pil_half
        return self._pick_src_pil()

    def set_zebra_enabled(self, enabled: bool):
        if self.show_zebra == enabled:
            return
        self.show_zebra = enabled
        if enabled:
            self._zebra_phase = 0
            self._zebra_elapsed.restart()
            self._zebra_timer.start()
        else:
            self._zebra_timer.stop()
        self.update()

    def set_hdr_enabled(self, enabled: bool):
        if self.show_hdr == enabled:
            return
        self.show_hdr = enabled
        self.update()
        
    def set_fit(self):
        self._mode = 'fit'
        self._zoom = 1.0
        self._top_left = QPoint(0, 0)
        self._apply_deferred_wheel()
        self.update()

    def set_loading(self, on: bool):
        self.loading = on; self.update()

    def set_selected(self, on: bool):
        self._selected = on; self.update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._src_pix() is not None and self._mode == 'fit':
            self._update_scaled()

    def _update_scaled(self):
        pm = self._src_pix()
        if not pm:
            super().setPixmap(QPixmap())
            self._pm_rect = QRect()
            return

        area = self.contentsRect()
        dpr = self.devicePixelRatioF()
        target_w_px = max(1, int(area.width() * dpr))
        target_h_px = max(1, int(area.height() * dpr))

        with _ptime(
            f"pm.scaled target={target_w_px}x{target_h_px}",
            warn_ms=10,
        ):
            pm2 = pm.scaled(
                QSize(target_w_px, target_h_px),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            pm2.setDevicePixelRatio(dpr)

        disp_w = max(1, int(round(pm2.width() / dpr)))
        disp_h = max(1, int(round(pm2.height() / dpr)))

        x = area.x() + (area.width() - disp_w) // 2
        y = area.y() + (area.height() - disp_h) // 2
        self._pm_rect = QRect(x, y, disp_w, disp_h)
        super().setPixmap(pm2)

    def _draw_histogram_overlay(self, painter: QPainter):
        if not self.show_zebra: return
        pil = self._pil_full or self._pil_half
        if pil is None: return
        if self._hist_cache is None:
            with _ptime("histogram compute (lazy, 512 cap)", warn_ms=12):
                pil_small = pil.convert('L')
                maxdim = max(pil_small.size)
                if maxdim > 512:
                    scale = 512.0 / maxdim
                    pil_small = pil_small.resize((int(pil_small.width * scale), int(pil_small.height * scale)), Image.BILINEAR)
                gray = np.array(pil_small, dtype=np.uint8)
                hist, _ = np.histogram(gray, bins=256, range=(0, 255))
                self._hist_cache = hist
        h_img, w_img = 80, 256
        r = self.rect()
        x0 = r.right() - w_img - 14
        y0 = r.top() + 14
        maxv = max(1, int(self._hist_cache.max()))
        painter.fillRect(QRect(x0-4, y0-4, w_img+8, h_img+8), QColor(0,0,0,160))
        painter.setPen(QPen(theme_qcolor('text.primary')))
        for x in range(w_img):
            v = int(self._hist_cache[x] / maxv * h_img)
            painter.drawLine(x0 + x, y0 + h_img, x0 + x, y0 + h_img - v)

    def _visible_geometry(self, src_pil: Optional[Image.Image] = None):
        base = self._pil_base or src_pil or self._pil_full or self._pil_half
        src  = src_pil or (self._pil_full or self._pil_half)
        if base is None or src is None:
            return None

        base_w, base_h = base.width, base.height
        if base_w <= 0 or base_h <= 0 or src.width <= 0 or src.height <= 0:
            return None

        if self._mode == 'fit':
            if self._pm_rect.isValid():
                pm_rect = QRect(self._pm_rect)
                s = pm_rect.height() / float(base_h) if base_h > 0 else 1.0
            else:
                area = self.rect()
                scale_w = area.width() / base_w if base_w > 0 else 1.0
                scale_h = area.height() / base_h if base_h > 0 else 1.0
                s = min(scale_w, scale_h)
                disp_w, disp_h = int(base_w * s), int(base_h * s)
                x = area.x() + (area.width() - disp_w) // 2
                y = area.y() + (area.height() - disp_h) // 2
                pm_rect = QRect(x, y, disp_w, disp_h)
        else:
            pm_rect = QRect(self._top_left, QSize(int(base_w * self._zoom), int(base_h * self._zoom)))
            s = self._zoom

        area = self.rect()
        vis = pm_rect.intersected(area)
        if not vis.isValid():
            return None

        sx = (vis.left() - pm_rect.left()) / s
        sy = (vis.top()  - pm_rect.top())  / s
        sw = vis.width()  / s
        sh = vis.height() / s

        sx = max(0.0, min(sx, base_w))
        sy = max(0.0, min(sy, base_h))
        sw = max(0.0, min(sw, base_w - sx))
        sh = max(0.0, min(sh, base_h - sy))

        scale_x = src.width  / float(base_w) if base_w > 0 else 1.0
        scale_y = src.height / float(base_h) if base_h > 0 else 1.0
        pil_box = (
            int(round(sx * scale_x)),
            int(round(sy * scale_y)),
            int(round((sx + sw) * scale_x)),
            int(round((sy + sh) * scale_y)),
        )

        return {
            "pm_rect": pm_rect,
            "target": QRectF(vis),
            "src_pil": pil_box,
            "scale": s,
            "base_w": base_w,
            "base_h": base_h,
            "src_w": src.width,
            "src_h": src.height,
        }

    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme_qcolor('bg.base'))

        if self._selected:
            rect_to_draw = self._pm_rect
            if self._mode == 'zoom' and self._pil_base and self._pil_base.width > 0 and self._pil_base.height > 0:
                rect_to_draw = QRect(
                    self._top_left,
                    QSize(int(self._pil_base.width * self._zoom), int(self._pil_base.height * self._zoom))
                )

            if rect_to_draw.isValid():
                padding = 6
                background_frame = rect_to_draw.adjusted(-padding, -padding, padding, padding)
                painter.fillRect(background_frame, theme_qcolor('accent.super'))

        photo_brush = theme_qcolor('bg.photo')

        if (self._rendered_pixmap and not self._rendered_pixmap.isNull()
                and not self.show_hdr):
            if self._mode == 'fit':
                if self._pm_rect.isValid():
                    painter.fillRect(self._pm_rect, photo_brush)
                painter.drawPixmap(self._pm_rect, self._rendered_pixmap)
            else:
                base = self._pil_base
                if base and base.width > 0 and base.height > 0:
                    target_rect = QRect(
                        self._top_left,
                        QSize(int(base.width * self._zoom), int(base.height * self._zoom))
                    )
                    painter.fillRect(target_rect, photo_brush)
                    painter.drawPixmap(target_rect, self._rendered_pixmap, self._rendered_pixmap.rect())

        else:
            src = self._pick_src_pil()
            if src:
                geom = self._visible_geometry(src_pil=src)
                if geom:
                    try:
                        tgt = geom["target"]
                        box = geom["src_pil"]
                        dpr = painter.device().devicePixelRatioF()
                        if self._mode == 'fit':
                            self._pm_rect = QRect(int(tgt.x()), int(tgt.y()), int(tgt.width()), int(tgt.height()))

                        target_qrect = QRect(int(tgt.x()), int(tgt.y()), int(tgt.width()), int(tgt.height()))
                        painter.fillRect(target_qrect, photo_brush)

                        quality_scaler = 1.0
                        tw = max(1, int(tgt.width() * dpr * quality_scaler))
                        th = max(1, int(tgt.height() * dpr * quality_scaler))

                        resize_filter = Image.BILINEAR
                        roi = src.crop(box).resize((tw, th), resize_filter)

                        if self.show_hdr:
                            ycbcr = roi.convert('YCbCr')
                            y, cb, cr = ycbcr.split()
                            y = y.point(_HDR_LUMA_LUT)
                            roi = Image.merge('YCbCr', (y, cb, cr)).convert('RGB')

                        qimg = ImageQt.ImageQt(roi)
                        painter.drawImage(tgt, qimg)
                    except Exception as e:
                        print(f"Error during temporary paint: {e}")


        self._draw_overlays(painter)
        self._draw_histogram_overlay(painter)

        if self.loading:
            painter.fillRect(self.rect(), QColor(0, 0, 0, 120))
            painter.setPen(Qt.white); f = painter.font(); f.setPointSize(f.pointSize()+6); f.setBold(True); painter.setFont(f)
            painter.drawText(self.rect(), Qt.AlignCenter, "Loading…")
               
    def _zebra_stripes(self, height: int, width: int) -> np.ndarray:
        if self._zebra_diagonal is None or self._zebra_diagonal.shape != (height, width):
            rows = np.arange(height, dtype=np.uint8)
            cols = np.arange(width, dtype=np.uint8)
            self._zebra_diagonal = (rows[:, None] + cols) & 15
        # Fractional phases leave the same integer pixels inside each stripe.
        phase = int(self._zebra_phase) % 16
        return ((self._zebra_diagonal + phase) & 15) < 8

    def _draw_overlays(self, painter: QPainter):
        src = self._pick_src_pil()
        if src is None:
            return
        geom = self._visible_geometry(src_pil=src)
        if geom is None:
            return

        tgt: QRectF = geom["target"]; box = geom["src_pil"]
        tw, th = int(tgt.width()), int(tgt.height())
        if tw < 2 or th < 2:
            return

        need_zebra = self.show_zebra
        need_peaking = False
        if not (need_zebra or need_peaking):
            return

        down = 1

        ds_w = max(1, tw // down); ds_h = max(1, th // down)

        roi_key = (box[0], box[1], box[2]-box[0], box[3]-box[1],
                  ds_w, ds_h, self._mode, need_peaking, ('H' if src is self._pil_half else 'F'))

        if not self._overlay_cache or self._overlay_cache.get("key") != roi_key:
            with _ptime(f"overlay ROI prepare {ds_w}x{ds_h}", warn_ms=5):
                roi_for_mask = src.crop(box).resize((ds_w, ds_h), Image.NEAREST)

            with _ptime("overlay mask compute(gray+hi/lo)", warn_ms=6):
                gray_pil = roi_for_mask.convert('L')
                gray_arr = np.array(gray_pil, dtype=np.uint8)
                
                cache = {"key": roi_key, "shape": gray_arr.shape}
                cache["mask_hi"] = (gray_arr >= 251)
                cache["mask_lo"] = (gray_arr <= 4)
                self._overlay_cache = cache

        H, W = self._overlay_cache["shape"][:2]
        overlay = np.zeros((H, W, 4), dtype=np.uint8)
        if need_zebra:
            stripe = self._zebra_stripes(H, W)
            mh = self._overlay_cache["mask_hi"]
            ml = self._overlay_cache["mask_lo"]
            overlay[mh & stripe] = [255, 39, 39, 255]
            overlay[(ml & stripe) & ~mh] = [75, 75, 255, 255]
            overlay[(ml & mh) & stripe]  = [255, 0, 255, 180]

        if overlay.any():
            with _ptime("overlay compose+draw", warn_ms=8):
                ov_img_small = Image.fromarray(overlay, mode='RGBA')
                ov_img = ov_img_small.resize((tw, th), Image.NEAREST)
                qimg = ImageQt.ImageQt(ov_img)
                painter.drawImage(tgt, qimg)

    def wheelEvent(self, e):
        pm = self._src_pix()
        delta = e.angleDelta().y()
        if delta == 0:
            return
        if delta > 0 and self._pil_full is None:
            self.zoom_requested.emit()

        if pm is None and self._pil_base is None:
            step = 1 if delta > 0 else -1
            self._wheel_queue += step
            self._wheel_pos = e.position().toPoint()
            return

        if self._mode != 'zoom':
            base = self._pil_base or self._pil_full or self._pil_half
            if base and self._pm_rect.isValid():
                s_fit = self._pm_rect.height() / float(base.height if base.height > 0 else 1)
            else:
                s_fit = 1.0

            self._zoom = max(0.01, s_fit)
            area = self.rect()
            if base:
                img_w = int(base.width * self._zoom)
                img_h = int(base.height * self._zoom)
            else:
                img_w = int(self.width() * self._zoom)
                img_h = int(self.height() * self._zoom)


            self._top_left = QPoint(
                int(area.center().x() - img_w / 2),
                int(area.center().y() - img_h / 2)
            )
            self._mode = 'zoom'
            self.set_rendered_pixmap(None)

        step = 1 if delta > 0 else -1
        factor = 1.25 ** step
        new_zoom = min(12.0, max(0.05, self._zoom * factor))
        c = e.position().toPoint()
        s_old = self._zoom
        T_old = self._top_left

        u_img_x = (c.x() - T_old.x()) / s_old
        u_img_y = (c.y() - T_old.y()) / s_old
        self._zoom = new_zoom
        T_new_x = int(c.x() - u_img_x * self._zoom)
        T_new_y = int(c.y() - u_img_y * self._zoom)
        self._top_left = QPoint(T_new_x, T_new_y)
        self._overlay_cache = None
        self.update()

    def _apply_deferred_wheel(self):
        if not self._wheel_queue or (self._src_pix() is None and self._pil_base is None):
            return

        c = self._wheel_pos or self.rect().center()

        if self._mode != 'zoom':
            base = self._pil_base or self._pil_full or self._pil_half
            if base and self._pm_rect.isValid():
                s_fit = self._pm_rect.height() / float(base.height if base.height > 0 else 1)
            else:
                s_fit = 1.0

            self._zoom = max(0.01, s_fit)
            area = self.rect()
            if base:
                img_w = int(base.width * self._zoom)
                img_h = int(base.height * self._zoom)
            else:
                pm = self._src_pix()
                img_w = int((pm.width() if pm else area.width()) * self._zoom)
                img_h = int((pm.height() if pm else area.height()) * self._zoom)

            self._top_left = QPoint(
                int(area.center().x() - img_w / 2),
                int(area.center().y() - img_h / 2)
            )
            self._mode = 'zoom'
            self.set_rendered_pixmap(None)

        steps = self._wheel_queue
        self._wheel_queue = 0
        step_unit = 1 if steps > 0 else -1

        for _ in range(abs(steps)):
            factor = 1.25 ** step_unit
            s_old = self._zoom
            T_old = self._top_left
            u_img_x = (c.x() - T_old.x()) / s_old
            u_img_y = (c.y() - T_old.y()) / s_old
            self._zoom = min(12.0, max(0.05, self._zoom * factor))
            T_new_x = int(c.x() - u_img_x * self._zoom)
            T_new_y = int(c.y() - u_img_y * self._zoom)
            self._top_left = QPoint(T_new_x, T_new_y)

        self._overlay_cache = None
        self.update()

    def mousePressEvent(self, e):
        if self._mode == 'zoom' and e.button() == Qt.LeftButton:
            self._dragging = True; self._drag_start = e.pos(); self._top_left_start = QPoint(self._top_left)
        super().mousePressEvent(e)
    def mouseMoveEvent(self, e):
        if self._mode == 'zoom' and self._dragging and self._drag_start is not None:
            delta = e.pos() - self._drag_start
            self._top_left = self._top_left_start + delta
            self._overlay_cache = None
            self.update()
        super().mouseMoveEvent(e)
    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._dragging = False
        super().mouseReleaseEvent(e)
                   
class Filmstrip(QWidget):
    COLOR_LABEL_MAP = {
        "Red":    QColor("#fa4a45"),
        "Yellow": QColor("#fbeb1c"),
        "Green":  QColor("#46cf4e"),
        "Blue":   QColor("#0085ff"),
        "Purple": QColor("#ad5bff"),
    }
  
    def __init__(self, loader, on_click, height=120, parent=None):
        super().__init__(parent)
        self.loader = loader
        self.on_click = on_click
        self.setMinimumHeight(height)
        self.items = []
        self.rects = []
        self.setMouseTracking(True)

    def set_items(self, items):
        self.items = items or []
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), theme_qcolor('bg.surface'))
        self.rects = []
        if not self.items:
            return
        margin = 8
        h = self.height() - margin*2
        w = int(h * 1.5)

        widths = [w] * len(self.items)

        cur_idx = next((i for i, it in enumerate(self.items) if it.get('current')), 0)
        cur_w = widths[cur_idx]
        center_x = self.rect().center().x()
        y = margin

        cur_left = center_x - cur_w // 2
        cur_rect = QRect(cur_left, y, cur_w, h)

        x_left = cur_left - margin
        for i in range(cur_idx-1, -1, -1):
            w = widths[i]
            r = QRect(x_left - w, y, w, h)
            self._draw_thumb(p, r, self.items[i])
            self.rects.append((r, self.items[i]['path']))
            x_left = r.left() - margin

        self._draw_thumb(p, cur_rect, self.items[cur_idx])
        self.rects.append((cur_rect, self.items[cur_idx]['path']))

        x_right = cur_left + cur_w + margin
        for i in range(cur_idx+1, len(self.items)):
            w = widths[i]
            r = QRect(x_right, y, w, h)
            self._draw_thumb(p, r, self.items[i])
            self.rects.append((r, self.items[i]['path']))
            x_right = r.right() + 1 + margin

    def _draw_thumb(self, p: QPainter, r: QRect, it: Dict):
        if not r.intersects(self.rect()):
            return
        pm = self.loader(it['path'], r.height())
        p.fillRect(r, theme_qcolor('bg.elevated'))

        if pm is not None and not pm.isNull():
            scaled_size = pm.size().scaled(r.size(), Qt.KeepAspectRatio)
            
            x = r.x() + (r.width() - scaled_size.width()) / 2
            y = r.y() + (r.height() - scaled_size.height()) / 2
            target_rect = QRect(int(x), int(y), scaled_size.width(), scaled_size.height())
            
            p.drawPixmap(target_rect, pm, pm.rect())
        
        self._draw_rating(p, r, it.get('rating', 0))
        
        labelBorderColor = theme_qcolor('border.default')
        selectedBorderWidth = 2
        currentLineWidth = 6

        if it.get('current'):
            pen = QPen(theme_qcolor('accent.muted'))
            pen.setWidth(currentLineWidth)
            p.setPen(pen)
            p.drawRect(r.adjusted(-3, -3, 3, 3))
            labelBorderColor = theme_qcolor('accent.muted')

        if it.get('selected'):
            pen = QPen(theme_qcolor('accent.super'))
            pen.setWidth(selectedBorderWidth)
            p.setPen(pen)
            p.drawRect(r)
            labelBorderColor = theme_qcolor('accent.super')
            
        self._draw_color_label(p, r, it.get('color_label', ''),labelBorderColor,selectedBorderWidth)
        
    def _draw_color_label(self, p: QPainter, r: QRect, label: str, borderColor: QColor, borderWidth: int):
        if not label or label not in self.COLOR_LABEL_MAP:
            return
        color = self.COLOR_LABEL_MAP[label]
        
        size = r.height() // 3 

        p1 = QPoint(r.left(), r.top())
        p2 = QPoint(r.left() + size, r.top())
        p3 = QPoint(r.left(), r.top() + size)
        triangle = QPolygon([p1, p2, p3])

        p.save()
        p.setRenderHint(QPainter.Antialiasing) 
        
        p.setBrush(color)
        p.setPen(Qt.NoPen) 
        p.drawPolygon(triangle)

        p.setPen(QPen(borderColor,borderWidth)) 
        p.drawLine(p2, p3)
        
        p.restore()

    def _draw_rating(self, p: QPainter, r: QRect, rating: int):
        if rating <= 0:
            return

        star_str_full = "★" * rating + "☆" * (5 - rating)
        available_width = r.width() - 4  

        font = p.font()
        font_size = 12  
        while font_size > 6:  
            font.setPointSize(font_size)
            p.setFont(font)
            fm = p.fontMetrics()
            text_width = fm.horizontalAdvance(star_str_full)
            if text_width <= available_width:
                break  
            font_size -= 1

        fm = p.fontMetrics()
        
        filled_str = "★" * rating
        filled_width = fm.horizontalAdvance(filled_str)
        
        empty_str = "☆" * (5 - rating)
        
        total_width = fm.horizontalAdvance(filled_str + empty_str)
        
        start_x = r.left() + (r.width() - total_width) // 2
        text_rect = QRect(start_x, r.bottom() - fm.height() - 2, total_width, fm.height())

        if filled_str:
            path = QPainterPath()
            path.addText(text_rect.left(), text_rect.top() + fm.ascent(), font, filled_str)

            pen = QPen(theme_qcolor('border.default'), 2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

            brush = QBrush(QColor(_HOTKEY_STAR_COLOR))
            p.setBrush(brush)
            p.setPen(Qt.NoPen)
            p.drawPath(path)
            p.setBrush(Qt.NoBrush)

        empty_rect = QRect(text_rect.left() + filled_width, text_rect.top(), text_rect.width() - filled_width, text_rect.height())
        p.setPen(theme_qcolor('text.tertiary'))
        p.drawText(empty_rect, Qt.AlignLeft | Qt.AlignVCenter, empty_str)
    def mousePressEvent(self, e):
        pos = e.position().toPoint()
        for r, path in self.rects:
            if r.contains(pos):
                if callable(self.on_click): self.on_click(path)
                break
        super().mousePressEvent(e)

class LoaderSignals(QObject):
    loaded = Signal(str, str)
    meta = Signal(str, dict)
    xmp = Signal(object, dict)
    load_failed = Signal(str, str)
    xmp_saved = Signal(str, bool)
    xmp_save_failed = Signal(str)
    thumb_ready = Signal(str, int, object)
    resized_pixmap_ready = Signal(str, QSize, object, bool)

@dataclass
class AppSettings:
    autosave_interval_min: int = 1
    raw_output_folder_name: str = "_selected_raw"
    jpeg_output_folder_name: str = "_selected_jpeg"
    hotkeys: Dict[str, str] = field(default_factory=lambda: OrderedDict(DEFAULT_HOTKEYS))

    def __post_init__(self):
        ordered = OrderedDict()
        for key, default_value in DEFAULT_HOTKEYS.items():
            ordered[key] = self.hotkeys.get(key, default_value)
        for key, value in self.hotkeys.items():
            if key not in ordered:
                ordered[key] = value
        self.hotkeys = ordered


@dataclass
class ExportResult:
    copied_raw: int
    raw_out_dir: str
    copied_jpg: int
    jpeg_out_dir: str
    selected_count: int
    dest_raw_count: int
    dest_jpeg_count: int


class ExportWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(ExportResult)
    error = Signal(str, str)
    canceled = Signal()

    def __init__(
        self,
        root: str,
        selected_raw_paths: List[str],
        raw_output_folder_name: str,
        jpeg_output_folder_name: str,
    ):
        super().__init__()
        self.root = root
        self.selected_raw_paths = selected_raw_paths
        self.raw_output_folder_name = raw_output_folder_name
        self.jpeg_output_folder_name = jpeg_output_folder_name
        self._cancel_requested = threading.Event()

    @Slot()
    def run(self):
        try:
            result = self._sync()
            if result is None or self._cancel_requested.is_set():
                self.canceled.emit()
            else:
                self.finished.emit(result)
        except Exception as exc:
            tb = traceback.format_exc()
            self.error.emit(str(exc), tb)

    def request_cancel(self):
        self._cancel_requested.set()

    def _sync(self) -> Optional[ExportResult]:
        def _needs_copy(src: str, dst: str) -> bool:
            try:
                s, d = os.stat(src), os.stat(dst)
                if s.st_size != d.st_size:
                    return True
                s_m = getattr(s, "st_mtime_ns", int(s.st_mtime * 1e9))
                d_m = getattr(d, "st_mtime_ns", int(d.st_mtime * 1e9))
                return s_m > d_m
            except FileNotFoundError:
                return True
            except Exception:
                return True

        selected_paths = [p for p in self.selected_raw_paths if os.path.isfile(p)]
        selected_count = len(selected_paths)
        raw_out_dir = os.path.join(self.root, self.raw_output_folder_name)
        jpeg_out_dir = os.path.join(self.root, self.jpeg_output_folder_name)

        os.makedirs(raw_out_dir, exist_ok=True)
        os.makedirs(jpeg_out_dir, exist_ok=True)

        selected_raw_by_base = {
            os.path.splitext(os.path.basename(p))[0]: p for p in selected_paths
        }
        root_jpegs_by_base = _list_paths_by_basename(self.root, {".jpg", ".jpeg"})

        dest_raw_by_base = _list_paths_by_basename(
            raw_out_dir, SUPPORTED_EXTS.union({".xmp"})
        )
        dest_jpg_by_base = _list_paths_by_basename(
            jpeg_out_dir, {".jpg", ".jpeg"}
        )

        if self._cancel_requested.is_set():
            return None

        for base, dst_paths in list(dest_raw_by_base.items()):
            if base not in selected_raw_by_base:
                for dst_path in dst_paths:
                    if self._cancel_requested.is_set():
                        return None
                    try:
                        os.remove(dst_path)
                    except Exception:
                        pass

        desired_jpg_bases = {
            b for b in selected_raw_by_base if b in root_jpegs_by_base
        }

        for base, dst_paths in list(dest_jpg_by_base.items()):
            if base not in desired_jpg_bases:
                for dst_path in dst_paths:
                    if self._cancel_requested.is_set():
                        return None
                    try:
                        os.remove(dst_path)
                    except Exception:
                        pass

        tasks: List[Tuple[str, str, str]] = []  # (src, dst, kind)
        for base, src_path in selected_raw_by_base.items():
            dst_path = os.path.join(raw_out_dir, os.path.basename(src_path))
            if _needs_copy(src_path, dst_path):
                tasks.append((src_path, dst_path, "raw"))
            src_xmp = os.path.splitext(src_path)[0] + ".xmp"
            dst_xmp = os.path.splitext(dst_path)[0] + ".xmp"
            if os.path.exists(src_xmp) and _needs_copy(src_xmp, dst_xmp):
                tasks.append((src_xmp, dst_xmp, "xmp"))

        for base in desired_jpg_bases:
            src_jpg = root_jpegs_by_base[base][0]
            dst_jpg = os.path.join(jpeg_out_dir, os.path.basename(src_jpg))
            if _needs_copy(src_jpg, dst_jpg):
                tasks.append((src_jpg, dst_jpg, "jpeg"))

        total_tasks = len(tasks) if tasks else 1
        self.progress.emit(0, total_tasks, "Preparing export...")

        copied_raw = 0
        copied_jpg = 0
        completed = 0

        for src, dst, kind in tasks:
            if self._cancel_requested.is_set():
                return None
            name = os.path.basename(src)
            self.progress.emit(completed, total_tasks, f"Copying {name}")
            try:
                shutil.copy2(src, dst)
            except Exception as exc:
                raise RuntimeError(f"Failed to copy {src} -> {dst}: {exc}") from exc
            completed += 1
            if kind == "raw":
                copied_raw += 1
            elif kind == "jpeg":
                copied_jpg += 1
            self.progress.emit(completed, total_tasks, f"Copied {name}")

        if self._cancel_requested.is_set():
            return None

        dest_raw_count = len(_list_paths_by_basename(raw_out_dir, SUPPORTED_EXTS))
        dest_jpeg_count = len(
            _list_paths_by_basename(jpeg_out_dir, {".jpg", ".jpeg"})
        )

        self.progress.emit(total_tasks, total_tasks, "Export complete.")

        return ExportResult(
            copied_raw=copied_raw,
            raw_out_dir=raw_out_dir,
            copied_jpg=copied_jpg,
            jpeg_out_dir=jpeg_out_dir,
            selected_count=selected_count,
            dest_raw_count=dest_raw_count,
            dest_jpeg_count=dest_jpeg_count,
        )

@dataclass
class RunningPreview:
    priority: Optional[int]
    token: flashraw.CancelToken = field(default_factory=flashraw.CancelToken)
    cancellable: bool = True

    @property
    def cancelled(self):
        return self.token.cancelled


class CullingWidget(QWidget):
    status_message = Signal(str, int)
    export_requested = Signal()

    def __init__(self, root: str, settings: AppSettings, workers: Optional[int] = None, parent=None):
        super().__init__(parent)
        self.settings = settings

        self.view = ImageView()
        self.view.zoom_requested.connect(self._request_current_full)
        self.filmstrip = Filmstrip(loader=self._filmstrip_loader, on_click=self._on_filmstrip_click, height=104)

        self.meta_bar = QWidget(); self.meta_bar.setObjectName("metaBar")
        mb = QHBoxLayout(self.meta_bar); mb.setContentsMargins(12,8,12,8); mb.setSpacing(8)

        self.meta_left = QLabel(); self.meta_left.setObjectName('metaLeft')
        self.meta_left.setText("")

        self.badge_filter = QLabel("All Photos"); self.badge_filter.setObjectName("badgeGhost")
        self.badge_selected = QLabel("Selected: 0"); self.badge_selected.setObjectName("badge")
        self.badge_zebra =   QLabel("Zebra OFF");    self.badge_zebra.setObjectName("badgeGhost")
        self.badge_hdr   =   QLabel("HDR OFF");      self.badge_hdr.setObjectName("badgeGhost")

        mb.addWidget(self.meta_left, 1)
        mb.addSpacing(8)
        mb.addWidget(self.badge_filter, 0, Qt.AlignRight)
        mb.addWidget(self.badge_selected, 0, Qt.AlignRight)
        mb.addWidget(self.badge_zebra,   0, Qt.AlignRight)
        mb.addWidget(self.badge_hdr,     0, Qt.AlignRight)
        

        root_box = QVBoxLayout(self); root_box.setContentsMargins(0,0,0,0); root_box.setSpacing(0)

        card = QWidget(); card.setObjectName("card")
        card_l = QVBoxLayout(card); card_l.setContentsMargins(0,0,0,0); card_l.setSpacing(0)
        self.view.setMinimumHeight(300); card_l.addWidget(self.view, 1)

        film_wrap = QWidget(); film_wrap.setObjectName("filmWrap")
        film_l = QVBoxLayout(film_wrap); film_l.setContentsMargins(0,0,0,0); film_l.setSpacing(0)
        film_l.addWidget(self.filmstrip)
        card_l.addWidget(film_wrap, 0)

        card_l.addWidget(self.meta_bar, 0)
        root_box.addWidget(card, 1)

        self.catalog = Catalog(root)
        self._selected_count = sum(1 for p in self.catalog.photos if p.selected)
        self._selected_indices: Optional[List[int]] = None
        self.idx = 0
        self.selected_view_only = False

        self.pil_full_cache: OrderedDict[str, Image.Image] = OrderedDict()
        self.pil_half_cache: OrderedDict[str, Image.Image] = OrderedDict()
        self.resized_pixmap_cache: OrderedDict[Tuple[str, int, int, bool], QPixmap] = OrderedDict()
        self.cache_resized_limit = 32
        self.cache_full_limit = 32
        self.cache_half_limit = 64
        self.cache_lock = threading.Lock()
        self._cache_estimated_bytes: int = 0
        self._cache_item_sizes: Dict[Tuple[str, str], int] = {}
        self._pm_thumb_cache: Dict[Tuple[str,int], QPixmap] = {}
        self._pm_thumb_limit = 256
        self._load_failures: set[str] = set()

        self.signals = LoaderSignals()
        self.signals.loaded.connect(self._on_loaded)
        self.signals.meta.connect(self._on_meta_ready)
        self.signals.xmp.connect(self._on_xmp_ready)
        self.signals.load_failed.connect(self._on_load_failed)
        self.signals.xmp_saved.connect(self._on_xmp_saved)
        self.signals.xmp_save_failed.connect(self._on_xmp_save_failed)
        self.signals.thumb_ready.connect(self._on_thumb_ready)
        self.signals.resized_pixmap_ready.connect(self._on_resized_pixmap_ready)

        self._taskq = []
        self._task_ready = threading.Condition()
        self._pending_tasks: Dict[Tuple, Tuple[Optional[int], int]] = {}
        self._task_counter = 0
        self._loader_stop = False
        self._running_tasks = 0
        self._full_running = 0
        self._running_previews: Dict[Tuple, RunningPreview] = {}
        self._filmstrip_running = False
        self._missing_embedded_thumbs: Set[str] = set()
        self._load_path: Optional[str] = None
        self._load_plan_path: Optional[str] = None
        self._last_preview_index: Optional[int] = None
        self._preview_direction = 1
        self._last_input_ts = 0.0
        default_workers = max(2, min(32, (os.cpu_count() or 4) - 1))
        self._num_workers = int(workers) if (workers and workers > 0) else default_workers
        self._preview_limit = min(2, self._num_workers)
        self._loader_threads: List[threading.Thread] = []
        for i in range(self._num_workers):
            t = threading.Thread(target=self._loader_loop, daemon=True, name=f"loader-{i}")
            t.start(); self._loader_threads.append(t)

        self.selections_path = os.path.join(root, 'selections.json')
        self._load_selections() 

        self.autosave_timer = QTimer(self); self.autosave_timer.setSingleShot(True)
        self.autosave_interval_timer = QTimer(self)
        self.update_autosave_interval()
        self.autosave_timer.timeout.connect(self.save_all_dirty_files)
        self.autosave_interval_timer.timeout.connect(self.save_all_dirty_files)
        self.autosave_interval_timer.start()


        self._schedule_timer = QTimer(self); self._schedule_timer.setSingleShot(True)
        self._schedule_timer.setInterval(80); self._schedule_timer.timeout.connect(self._schedule_loading_plan_fire)

        self._full_delay_timer = QTimer(self); self._full_delay_timer.setSingleShot(True)
        self._full_delay_timer.setInterval(1000); self._full_delay_timer.timeout.connect(self._on_full_delay_fire)
        self._full_wait_target: Optional[str] = None

        self._heavy_load_scheduler = QTimer(self); self._heavy_load_scheduler.setSingleShot(True)
        self._heavy_load_scheduler.setInterval(80); self._heavy_load_scheduler.timeout.connect(self._schedule_heavy_load)

        self._meta_cache: Dict[str, Dict[str,str]] = {}

        self.zebra_toggled = False
        self.hdr_toggled = False
        self._hotkey_bindings: Dict[str, List[QAction]] = {}

        self.status_restore_timer = QTimer(self); self.status_restore_timer.setSingleShot(True)
        self.status_restore_timer.timeout.connect(self._refresh_statusbar)

        self._create_actions()
        self.update_settings()
        QApplication.instance().installEventFilter(self)

        self._update_filter_badge()
        self._show_current()
        self._schedule_heavy_load()

        if not self.catalog.photos:
            QMessageBox.information(self, "Information", "No supported photo files found.")
        self.setStyleSheet(f"""
            QWidget#card {{
                background:{theme_color('bg.surface')};
                border:1px solid {theme_color('border.default')};
                border-radius:0px;
            }}
            QWidget#filmWrap {{
                background:{theme_color('bg.elevated')};
                border-top:1px solid {theme_color('border.default')};
            }}
            QWidget#metaBar {{
                background:{theme_color('bg.surface')};
                border-top: 1px solid {theme_color('border.default')};
            }}
            QLabel#metaLeft {{
                color:{theme_color('text.primary')};
            }}
            QLabel#badge, QLabel#badgeGhost {{
                padding:4px 10px;
                border-radius:999px;
                font-size:10pt;
            }}
            QLabel#badge {{
                background:{theme_color('accent.muted')};
                color:{theme_color('badge.text')};
                border:1px solid {theme_color('accent.primary')};
            }}
            QLabel#badgeGhost {{
                background:{theme_color('bg.surface')};
                color:{theme_color('text.secondary')};
                border:1px solid {theme_color('border.default')};
            }}
        """)

    def update_settings(self):
        self.update_autosave_interval()
        self._apply_hotkeys()
        self._rebuild_hotkey_bindings()

    def update_autosave_interval(self):
        self.autosave_interval_timer.setInterval(self.settings.autosave_interval_min * 60 * 1000)

    def _create_actions(self):
        self.actions: Dict[str, QAction] = {}
        action_map = {
            # 'save': self.save_all_dirty_files,
            'quit': self.window().close,
            'next': self.next_photo,
            'prev': self.prev_photo,
            'toggle_select': self.toggle_select,
            'unselect': self.unselect_current,
            'export': self.export_selected,
            'help': self.show_help,
            'toggle_zebra': self.toggle_zebra,
            'toggle_hdr': self.toggle_hdr,
            'toggle_selected_view': self.toggle_selected_view,
        }
        for name, callback in action_map.items():
            action = QAction(self)
            action.triggered.connect(callback)
            self.actions[name] = action
            self.addAction(action)

        for rating in range(1, 6):
            action = QAction(self)
            action.triggered.connect(lambda checked=False, r=rating: self.set_rating(r))
            name = f'rate_{rating}'
            self.actions[name] = action
            self.addAction(action)

        color_map = {
            'label_red': 'Red',
            'label_yellow': 'Yellow',
            'label_green': 'Green',
            'label_blue': 'Blue',
            'label_purple': 'Purple',
        }
        for name, label in color_map.items():
            action = QAction(self)
            action.triggered.connect(lambda checked=False, lbl=label: self.set_color_label(lbl))
            self.actions[name] = action
            self.addAction(action)
        self._apply_hotkeys()

    def _apply_hotkeys(self):
        for name, key_sequence_str in self.settings.hotkeys.items():
            if name in self.actions:
                sequences = [QKeySequence(s.strip()) for s in key_sequence_str.split(',') if s.strip()]
                self.actions[name].setShortcuts(sequences)

    def _rebuild_hotkey_bindings(self):
        relevant_names = [
            *(f'rate_{i}' for i in range(1, 6)),
            'label_red', 'label_yellow', 'label_green', 'label_blue', 'label_purple',
            'toggle_zebra', 'toggle_hdr', 'toggle_selected_view',
        ]

        bindings: Dict[str, List[QAction]] = {}
        for name in relevant_names:
            action = self.actions.get(name)
            if not action:
                continue
            try:
                shortcuts = action.shortcuts()
            except Exception:
                shortcuts = []
            for seq in shortcuts:
                text = seq.toString(QKeySequence.PortableText)
                if not text:
                    continue
                bindings.setdefault(text, []).append(action)

        self._hotkey_bindings = bindings

    def _update_filter_badge(self):
        if getattr(self, 'badge_filter', None) is None:
            return
        if self.selected_view_only:
            self.badge_filter.setText("Selected Only")
            self.badge_filter.setObjectName("badge")
        else:
            self.badge_filter.setText("All Photos")
            self.badge_filter.setObjectName("badgeGhost")
        self.badge_filter.style().unpolish(self.badge_filter); self.badge_filter.style().polish(self.badge_filter)

    def _active_indices(self) -> Sequence[int]:
        if not self.selected_view_only:
            return range(len(self.catalog.photos))
        if self._selected_indices is None:
            self._selected_indices = [i for i, ph in enumerate(self.catalog.photos) if ph.selected]
        return self._selected_indices

    def _current_position(self, indices: Optional[Sequence[int]] = None) -> int:
        indices = indices if indices is not None else self._active_indices()
        if isinstance(indices, range):
            return indices.index(self.idx) if self.idx in indices else -1
        pos = bisect_left(indices, self.idx)
        return pos if pos < len(indices) and indices[pos] == self.idx else -1

    def _update_view_after_selection_change(self, reference_index: Optional[int] = None):
        if not self.selected_view_only:
            return

        indices = self._active_indices()
        if not indices:
            self.selected_view_only = False
            self._update_filter_badge()
            self._show_toast("No selected photos - showing all photos")
            if self.catalog.photos:
                self.idx = max(0, min(self.idx, len(self.catalog.photos) - 1))
            return

        if self._current_position(indices) >= 0:
            return

        ref = reference_index if reference_index is not None else self.idx
        self.idx = indices[min(bisect_left(indices, ref), len(indices) - 1)]

    def eventFilter(self, obj, ev: QEvent):
        if ev.type() in (QEvent.Type.KeyPress, QEvent.Type.Wheel, QEvent.Type.MouseButtonPress):
            self._note_user_input()

        capture_widget = None
        key_sequence_cls = globals().get("KeySequenceEdit")
        if key_sequence_cls is not None:
            capture_widget = key_sequence_cls.active_capture_widget()
        capture_active = capture_widget is not None

        if capture_active and ev.type() in (QEvent.Type.Shortcut, QEvent.Type.ShortcutOverride):
            try:
                ev.accept()
            except Exception:
                pass
            return True

        if ev.type() == QEvent.Type.KeyPress:
            if capture_active:
                return False
            is_capture_active = getattr(obj, "is_hotkey_capture_active", None)
            if callable(is_capture_active) and is_capture_active():
                return False

        if ev.type() == QEvent.Type.KeyPress and not ev.isAutoRepeat():
            key_sequence = QKeySequence(ev.keyCombination())
            portable = key_sequence.toString(QKeySequence.PortableText)
            actions = self._hotkey_bindings.get(portable, []) if portable else []

            if not actions and ev.modifiers() == Qt.NoModifier:
                fallback = QKeySequence(ev.key())
                portable_fallback = fallback.toString(QKeySequence.PortableText)
                if portable_fallback and portable_fallback != portable:
                    actions = self._hotkey_bindings.get(portable_fallback, [])

            handled = False
            for action in actions:
                if action and action.isEnabled():
                    action.trigger()
                    handled = True
            if handled:
                return True

        return super().eventFilter(obj, ev)

    def _note_user_input(self):
        now = time.monotonic()
        self._last_input_ts = now

    def _is_metadata_save_task(self, fn, args) -> bool:
        if getattr(fn, "_srp_metadata_save", False):
            return True
        if getattr(fn, "__name__", "") != "_write_task_with_cleanup":
            return False
        return len(args) >= 4 and isinstance(args[2], Photo)

    def _restore_cancelled_save_task(self, args) -> bool:
        try:
            photo_obj = args[2]
            version = args[3]
        except Exception:
            return False
        if not isinstance(photo_obj, Photo):
            return False
        restored = False
        with photo_obj.lock:
            if photo_obj.saving_version == version:
                photo_obj.saving_version = None
                restored = True
        return restored

    def _flush_queue(self, preserve_metadata: bool = True, preserve_keys: Optional[Set[Tuple]] = None):
        with self._task_ready:
            retained = []
            for item in self._taskq:
                priority, order, key, fn, args = item
                if key is not None and self._pending_tasks.get(key) != (priority, order):
                    continue
                is_save_task = self._is_metadata_save_task(fn, args)
                keep_for_plan = preserve_keys is not None and key in preserve_keys
                if keep_for_plan or (preserve_metadata and is_save_task):
                    retained.append(item)
                else:
                    if is_save_task:
                        self._restore_cancelled_save_task(args)
                    if key is not None:
                        del self._pending_tasks[key]
            _plog(f"flush queue: removed={len(self._taskq) - len(retained)}, preserved={len(retained)}")
            self._taskq = retained
            heapify(self._taskq)
            self._task_ready.notify_all()
        
    def _recalculate_selected_count(self):
        self._selected_count = sum(1 for x in self.catalog.photos if x.selected)
        self._selected_indices = None

    def _apply_selection_change(self, previous: bool, current: bool):
        prev = bool(previous)
        cur = bool(current)
        if prev == cur:
            return
        self._selected_indices = None
        self._selected_count += 1 if cur else -1
        self._selected_count = max(0, min(self._selected_count, len(self.catalog.photos)))

    def _update_selected_badge_fast(self):
        self.badge_selected.setText(f"Selected: {self._selected_count}")
        self.badge_selected.repaint()

    def _preempt_for_preview(self, key: Tuple, priority: int):
        if key[0] != self._load_path and self._load_plan_path != self._load_path:
            return
        is_raw = os.path.splitext(key[0])[1].lower() in SUPPORTED_EXTS
        if (self._running_tasks < self._num_workers
                and (not is_raw or len(self._running_previews) < self._preview_limit)):
            return
        if any(preview.cancelled for preview in self._running_previews.values()):
            return
        candidates = (
            preview for preview in self._running_previews.values()
            if preview.cancellable and (preview.priority is None or preview.priority > priority)
        )
        victim = max(candidates, key=lambda preview: (preview.priority is None, preview.priority or 0), default=None)
        if victim is not None:
            victim.token.cancel()

    def _take_loader_task(self):
        with self._task_ready:
            while not self._loader_stop:
                blocked = []
                task = None
                hot = self._is_user_hot()
                full_limit = 1 if hot else max(1, min(3, self._num_workers // 2))
                while self._taskq:
                    item = heappop(self._taskq)
                    priority, order, key, _, _ = item
                    if key is not None and self._pending_tasks.get(key) != (priority, order):
                        continue
                    full = key is not None and key[1] == 'full'
                    prefetch = full and key[0] != self._load_path
                    if prefetch and self._load_plan_path != self._load_path:
                        del self._pending_tasks[key]
                        continue
                    # Leave blocked RAW jobs queued so preview workers can take other work.
                    if full and (self._full_running >= full_limit or (prefetch and hot and self._num_workers == 1)):
                        blocked.append(item)
                        continue
                    filmstrip = priority == FILMSTRIP_LOAD_PRIORITY
                    reserve_worker = self._num_workers > 1 and self._running_tasks >= self._num_workers - 1
                    preview = (key is not None and key[1] == 'half'
                               and os.path.splitext(key[0])[1].lower() in SUPPORTED_EXTS)
                    if (preview and priority != FILMSTRIP_LOAD_PRIORITY
                            and key[0] != self._load_path and self._load_plan_path != self._load_path):
                        blocked.append(item)
                        continue
                    if preview and len(self._running_previews) >= self._preview_limit:
                        self._preempt_for_preview(key, priority)
                        blocked.append(item)
                        continue
                    if filmstrip and (hot or reserve_worker or self._filmstrip_running):
                        blocked.append(item)
                        continue
                    if key is not None and key[1] == 'extract_thumb' and (key[0], 'half') in self._pending_tasks:
                        blocked.append(item)
                        continue
                    if reserve_worker and self._filmstrip_running and key is not None:
                        if key[1] in ('half', 'full') and key[0] != self._load_path:
                            blocked.append(item)
                            continue
                    if key is not None:
                        self._pending_tasks[key] = (None, order)
                    self._running_tasks += 1
                    if full:
                        self._full_running += 1
                    if filmstrip:
                        self._filmstrip_running = True
                    if preview:
                        self._running_previews[key] = RunningPreview(priority)
                    task = item, full, filmstrip
                    break
                for item in blocked:
                    heappush(self._taskq, item)
                if task is not None:
                    return task
                self._task_ready.wait(timeout=0.1 if blocked and hot else None)
        return None

    def _loader_loop(self):
        while (task := self._take_loader_task()) is not None:
            (_, _, key, fn, args), full, filmstrip = task
            try:
                fn(*args)
            except Exception as e:
                print("Loader error:", e)
            finally:
                with self._task_ready:
                    if key is not None:
                        del self._pending_tasks[key]
                    self._running_tasks -= 1
                    if full:
                        self._full_running -= 1
                    if filmstrip:
                        self._filmstrip_running = False
                    preview = self._running_previews.pop(key, None)
                    if (preview is not None and preview.cancelled
                            and preview.priority is not None and self._get_pil_full_cached(key[0]) is None):
                        self._post_task(preview.priority, fn, *args, key=key)
                    self._task_ready.notify_all()

    def _post_task(self, priority: int, fn, *args, key: Optional[Tuple] = None):
        with self._task_ready:
            self._task_counter += 1
            if key is not None:
                self._pending_tasks[key] = (priority, self._task_counter)
            heappush(self._taskq, (priority, self._task_counter, key, fn, args))
            if key is not None and key[1] == 'half':
                self._preempt_for_preview(key, priority)
            self._task_ready.notify()
            if _prof_enabled():
                _plog(f"enqueue prio={priority} qsize={len(self._taskq)}")

    def _touch(self, od: OrderedDict, key, limit: int):
        if key in od: od.move_to_end(key)
        while len(od) > limit:
            od.popitem(last=False)

    def _enforce_cache_limits_locked(self, kind: str, limit: int):
        cache = self.pil_full_cache if kind == 'full' else self.pil_half_cache
        while len(cache) > limit:
            key, pil = cache.popitem(last=False)
            removed_size = self._cache_item_sizes.pop((kind, key), None)
            if removed_size is None:
                removed_size = _estimate_pil_bytes(pil)
            self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - removed_size)
        self._enforce_memory_budget_locked()

    def _enforce_memory_budget_locked(self):
        if psutil is None:
            return
        try:
            vm = psutil.virtual_memory()
        except Exception:
            return
        if not vm:
            return
        total = getattr(vm, 'total', None) or 0
        available = getattr(vm, 'available', None) or 0
        if total <= 0 or available <= 0:
            return

        target = max(64 * 1024 * 1024, int(min(total * 0.15, available * 0.5)))

        while self._cache_estimated_bytes > target and self.pil_full_cache:
            key, pil = self.pil_full_cache.popitem(last=False)
            removed_size = self._cache_item_sizes.pop(('full', key), None)
            if removed_size is None:
                removed_size = _estimate_pil_bytes(pil)
            self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - removed_size)
            self.cache_full_limit = max(8, min(self.cache_full_limit, len(self.pil_full_cache)))

        while self._cache_estimated_bytes > target and self.pil_half_cache:
            key, pil = self.pil_half_cache.popitem(last=False)
            removed_size = self._cache_item_sizes.pop(('half', key), None)
            if removed_size is None:
                removed_size = _estimate_pil_bytes(pil)
            self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - removed_size)
            self.cache_half_limit = max(16, min(self.cache_half_limit, len(self.pil_half_cache)))

        self._cache_estimated_bytes = max(0, self._cache_estimated_bytes)

    def _get_pil_full_cached(self, path: str) -> Optional[Image.Image]:
        with self.cache_lock: return self.pil_full_cache.get(path)
    def _get_pil_half_cached(self, path: str) -> Optional[Image.Image]:
        with self.cache_lock: return self.pil_half_cache.get(path)
    def _put_pil_full(self, path: str, pil: Image.Image):
        if pil is None:
            return
        size = _estimate_pil_bytes(pil)
        with self.cache_lock:
            prev = self.pil_full_cache.pop(path, None)
            if prev is not None:
                prev_size = self._cache_item_sizes.pop(('full', path), None)
                if prev_size is not None:
                    self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - prev_size)
                else:
                    self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - _estimate_pil_bytes(prev))
            self.pil_full_cache[path] = pil
            self._cache_item_sizes[('full', path)] = size
            self._cache_estimated_bytes += size
            self._enforce_cache_limits_locked('full', self.cache_full_limit)
    def _put_pil_half(self, path: str, pil: Image.Image):
        if pil is None:
            return
        size = _estimate_pil_bytes(pil)
        with self.cache_lock:
            prev = self.pil_half_cache.pop(path, None)
            if prev is not None:
                prev_size = self._cache_item_sizes.pop(('half', path), None)
                if prev_size is not None:
                    self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - prev_size)
                else:
                    self._cache_estimated_bytes = max(0, self._cache_estimated_bytes - _estimate_pil_bytes(prev))
            self.pil_half_cache[path] = pil
            self._cache_item_sizes[('half', path)] = size
            self._cache_estimated_bytes += size
            self._enforce_cache_limits_locked('half', self.cache_half_limit)
    def _get_resized_pixmap(self, path: str, size: QSize, full: bool = False) -> Optional[QPixmap]:
        key = (path, size.width(), size.height(), full)
        with self.cache_lock:
            return self.resized_pixmap_cache.get(key)

    def _put_resized_pixmap(self, path: str, size: QSize, pixmap: QPixmap, full: bool = False):
        key = (path, size.width(), size.height(), full)
        with self.cache_lock:
            self.resized_pixmap_cache[key] = pixmap; self._touch(self.resized_pixmap_cache, key, self.cache_resized_limit)

    def _enqueue(self, priority: int, key: Tuple, fn, *args):
        with self._task_ready:
            pending = self._pending_tasks.get(key)
            if pending is not None:
                queued_priority, _ = pending
                if queued_priority is None:
                    preview = self._running_previews.get(key)
                    if preview is not None and (preview.priority is None or priority < preview.priority):
                        preview.priority = priority
                    return
                if queued_priority <= priority:
                    return
            self._post_task(priority, fn, *args, key=key)

    def _enqueue_load(self, path: str, kind: str, priority: int):
        key = (path, kind); self._enqueue(priority, key, self._worker_entry, path, kind)
    def _enqueue_meta(self, path: str):
        key = (path, 'meta'); self._enqueue(-89, key, self._worker_entry, path, 'meta')
    def _enqueue_thumb(self, path: str, target_h: int, priority: int):
        if (path, target_h) in self._pm_thumb_cache:
            return
        key = (path, 'thumb', target_h); self._enqueue(priority, key, self._worker_build_thumb, path, target_h)
    def _enqueue_build_resized_pixmap(self, path: str, size: QSize, priority: int, full: bool = False):
        if self._get_resized_pixmap(path, size, full) is not None:
            return
        key = (path, 'resized_full_pixmap' if full else 'resized_pixmap', size.width(), size.height())
        self._enqueue(priority, key, self._worker_build_resized_pixmap, path, size, full)

    def _worker_entry(self, path: str, kind: str):
        if kind == 'half':
            with _ptime(f"worker half postprocess {os.path.basename(path)}", warn_ms=40):
                preview = self._running_previews.get((path, kind))
                if preview is None:
                    pil = load_half_pil(path)
                else:
                    try:
                        pil = _decode_flashraw(path, half=True, cancel=preview.token)
                    except flashraw.CancelledError:
                        return
            with self._task_ready:
                if preview is not None:
                    preview.cancellable = False
                    if preview.cancelled:
                        return
                if pil is None:
                    self.signals.load_failed.emit(path, 'half')
                else:
                    self._put_pil_half(path, pil)
                self.signals.loaded.emit(path, 'half')
        elif kind == 'full':
            with _ptime(f"worker full postprocess {os.path.basename(path)}", warn_ms=80):
                pil = load_full_pil(path)
            if pil is None:
                self.signals.load_failed.emit(path, 'full')
            else:
                self._put_pil_full(path, pil)
            self.signals.loaded.emit(path, 'full')
        elif kind == 'meta':
            with _ptime(f"worker meta {os.path.basename(path)}", warn_ms=40):
                m = self._read_metadata_heavy(path)
            pil = self._get_pil_full_cached(path) or self._get_pil_half_cached(path)
            if pil and 'size' not in m: m['size'] = f"{pil.size[0]}x{pil.size[1]}"
            self.signals.meta.emit(path, m)

    def _worker_read_xmp(self, photo: Photo):
        with photo.lock:
            if photo.xmp_loaded:
                return
        with _ptime(f"worker xmp {os.path.basename(photo.path)}", warn_ms=10):
            data = read_xmp_sidecar(photo.path)
        self.signals.xmp.emit(photo, data)

    def _worker_build_resized_pixmap(self, path: str, bounding_box_size: QSize, full: bool = False):
        if self._get_resized_pixmap(path, bounding_box_size, full) is not None:
            return
        pil = self._get_pil_full_cached(path) if full else self._get_pil_half_cached(path)
        if pil is None:
            _plog(f"[!!!] build_resized_pixmap FAILED for {os.path.basename(path)}")
            return

        box_w, box_h = bounding_box_size.width(), bounding_box_size.height()
        if box_w <= 0 or box_h <= 0:
            return

        img_w, img_h = pil.size
        if img_w <= 0 or img_h <= 0:
            return

        scale = min(box_w / img_w, box_h / img_h)
        target_w = int(img_w * scale)
        target_h = int(img_h * scale)
        if target_w <= 0 or target_h <= 0:
            return

        with _ptime(f"worker pixmap resize {os.path.basename(path)} -> {target_w}x{target_h}", warn_ms=20):
            try:
                resize_filter = getattr(Image, 'LANCZOS', Image.BILINEAR)
                pil_resized = pil.resize((target_w, target_h), resize_filter)

                qimg = ImageQt.ImageQt(pil_resized.convert("RGBA"))
                qimg = qimg.convertToFormat(QImage.Format_ARGB32_Premultiplied)
            except Exception as e:
                print(f"Error resizing image for {path}: {e}")
                return

        self.signals.resized_pixmap_ready.emit(path, bounding_box_size, qimg, full)


    def _worker_build_thumb(self, path: str, target_h: int):
        pil = self._get_pil_half_cached(path) or self._get_pil_full_cached(path)
        if pil is None: return
        pw, ph = pil.size
        if ph <= 0: return
        ratio = target_h / float(ph); tw, th = max(1, int(pw * ratio)), target_h
        with _ptime(f"worker thumb resize {os.path.basename(path)} -> {target_h}px", warn_ms=10):
            try: thumb = pil.resize((tw, th), Image.BILINEAR)
            except Exception: thumb = pil
        self.signals.thumb_ready.emit(path, target_h, thumb)

    def _worker_extract_thumb(self, path: str, target_h: int, current_path: str):
        if self._get_pil_half_cached(path) is not None or self._get_pil_full_cached(path) is not None:
            self._worker_build_thumb(path, target_h)
            return
        try:
            with flashraw.open(path) as raw:
                embedded_preview = raw.preview()
            if embedded_preview is not None and embedded_preview.data:
                with Image.open(io.BytesIO(embedded_preview.data)) as embedded:
                    exif = embedded.getexif()
                    if 274 not in exif:
                        exif[274] = embedded_preview.info.orientation
                    preview = ImageOps.exif_transpose(embedded)
                preview.thumbnail((preview.width, target_h), Image.BILINEAR)
                self.signals.thumb_ready.emit(path, target_h, preview)
                return
        except (flashraw.FlashRawError, OSError, ValueError, Image.DecompressionBombError) as e:
            _plog(f"embedded thumbnail unavailable for {os.path.basename(path)}: {e}")
        with self._task_ready:
            self._missing_embedded_thumbs.add(path)
            if self._load_path == current_path and path not in self._load_failures:
                self._enqueue_load(path, 'half', FILMSTRIP_LOAD_PRIORITY)

    def _read_metadata_heavy(self, path: str) -> Dict[str, str]:
        ext = os.path.splitext(path)[1].lower(); meta: Dict[str, str] = {}
        try:
            if ext in {'.jpg', '.jpeg'}: meta.update(_jpeg_exif_as_meta(path))
            else: meta.update(_raw_meta_as_meta(path))
        except Exception: pass
        return meta

    def _set_meta_label(self, m: Dict[str,str]):
        aperture = m.get('fnumber_text') or (f"f/{m.get('fnumber')}" if m.get('fnumber') else '')
        shutter  = m.get('exp_text')     or (f"{m.get('exp')}s" if m.get('exp') else '')
        iso_val = m.get('iso'); iso_str = f"ISO {iso_val}" if iso_val else ''
        parts = [x for x in [m.get('fl'), aperture, shutter, iso_str, m.get('size')] if x]
        main_line = '  |  '.join(parts)
        cam_parts = [x for x in [m.get('make'), m.get('model')] if x]; cam_line = ' '.join(cam_parts)
        lens_line = m.get('lens', ''); dt_line = m.get('dt', '')
        html = f"""
            <div style=\"margin:0; padding:0;\">
              <div style=\"margin:0; padding:0; font-weight:600; color:{theme_color('text.primary')};\">{_h(main_line)}
                <span style=\"color:{theme_color('text.secondary')};\">&nbsp;&nbsp;|&nbsp;&nbsp;{_h(dt_line)}</span>
              </div>
              <div style=\"margin:0; padding:0; font-size:9pt; color:{theme_color('text.secondary')};\">{_h(cam_line)}
                <span style=\"color:{theme_color('text.tertiary')};\">&nbsp;&nbsp;|&nbsp;&nbsp;{_h(lens_line)}</span>
              </div>
            </div>"""
        self.meta_left.setText(html)

    def _update_metadata(self, path: str):
        m_heavy = self._meta_cache.get(path)
        if m_heavy is None:
            self._enqueue_meta(path)
            m_heavy = {}
        m_final = dict(m_heavy)
        m_final.pop('size', None)
        displayed = self.view._displayed_source()
        if displayed is not None:
            prefix = ''
            if displayed is self.view._pil_half:
                prefix = f"({displayed.info.get('raw_preview_size', 'Half')}) "
            m_final['size'] = f"{prefix}{displayed.width}x{displayed.height}"
        current = self._current()
        if not m_final.get('dt') and current and current.path == path:
            m_final['dt'] = f"Modified {current.timestamp:%Y-%m-%d %H:%M:%S}"
        self._set_meta_label(m_final)

    def show_help(self):
        parent_widget = self.window()
        if not isinstance(parent_widget, QWidget):
            parent_widget = self
        dialog = HotkeyDialog(parent_widget, self.settings.hotkeys)
        dialog.exec()

    def _current(self) -> Optional[Photo]:
        if not self.catalog.photos: return None
        return self.catalog.photos[self.idx]

    def next_photo(self):
        indices = self._active_indices()
        if not indices:
            return
        pos = self._current_position(indices)
        if pos < 0:
            self.idx = indices[0]
            self._show_current()
            return
        if pos + 1 < len(indices):
            self.idx = indices[pos + 1]
            self._show_current()

    def prev_photo(self):
        indices = self._active_indices()
        if not indices:
            return
        pos = self._current_position(indices)
        if pos < 0:
            self.idx = indices[0]
            self._show_current()
            return
        if pos > 0:
            self.idx = indices[pos - 1]
            self._show_current()

    def _load_xmp_if_needed(self, photo: Photo):
        """Schedule a read from disk if the photo's XMP data is not loaded yet."""
        if not photo.xmp_loaded:
            self._enqueue(-95, (photo.path, 'xmp'), self._worker_read_xmp, photo)

    def toggle_select(self):
        p = self._current()
        if not p: return

        self._load_xmp_if_needed(p)
        current_index = self.idx
        previous_selected = p.selected
        p.update_xmp({'selected': not p.selected})
        self._apply_selection_change(previous_selected, p.selected)

        self._update_selected_badge_fast()
        self._update_view_after_selection_change(current_index)
        self._show_current()
        self.autosave_timer.start(1500)

    def unselect_current(self):
        p = self._current()
        if not p: return
        if p.selected:
            self._load_xmp_if_needed(p)
            current_index = self.idx
            previous_selected = p.selected
            p.update_xmp({'selected': False})
            self._apply_selection_change(previous_selected, p.selected)

            self._update_selected_badge_fast()
            self._update_view_after_selection_change(current_index)
            self._show_current()
            self.autosave_timer.start(1500)

    def set_rating(self, rating: int):
        p = self._current()
        if not p or not (0 <= rating <= 5): return
        
        self._load_xmp_if_needed(p)
        
        new_rating = 0 if p.rating == rating else rating
        p.update_xmp({'rating': new_rating})
        
        self._show_temporary_status(f"Rating set to {p.rating} star(s)", 1000)
        self._update_filmstrip()
        self.autosave_timer.start(1500)

    def set_color_label(self, label: Optional[str]):
        p = self._current()
        if not p: return
        
        self._load_xmp_if_needed(p)
        
        new_label = "" if p.color_label == label else (label or "")
        p.update_xmp({'color_label': new_label})
        
        self._show_temporary_status(f"Color label set to {p.color_label or 'None'}", 1000)
        self._update_filmstrip()
        self.autosave_timer.start(1500)

    def toggle_zebra(self):
        self.zebra_toggled = not self.zebra_toggled
        self.view.set_zebra_enabled(self.zebra_toggled)
        self.badge_zebra.setText("Zebra ON" if self.zebra_toggled else "Zebra OFF")
        self.badge_zebra.setObjectName("badge" if self.zebra_toggled else "badgeGhost")
        self.badge_zebra.style().unpolish(self.badge_zebra); self.badge_zebra.style().polish(self.badge_zebra)
        self._show_temporary_status(f"Zebra/Histogram: {'ON' if self.zebra_toggled else 'OFF'}", 1000)

    def toggle_hdr(self):
        self.hdr_toggled = not self.hdr_toggled
        self.view.set_hdr_enabled(self.hdr_toggled)
        self.badge_hdr.setText("Faux HDR ON" if self.hdr_toggled else "Faux HDR OFF")
        self.badge_hdr.setObjectName("badge" if self.hdr_toggled else "badgeGhost")
        self.badge_hdr.style().unpolish(self.badge_hdr); self.badge_hdr.style().polish(self.badge_hdr)
        self._show_temporary_status(f"Faux HDR Preview: {'ON' if self.hdr_toggled else 'OFF'}", 1000)

    def toggle_selected_view(self):
        self.selected_view_only = not self.selected_view_only
        indices = self._active_indices()
        if self.selected_view_only and not indices:
            self.selected_view_only = False
            self._show_toast("No selected photos to display")
            self._update_filter_badge()
            return
        if indices:
            if self.idx not in indices:
                self.idx = indices[0]
        self._update_filter_badge()
        self._show_current()
        self._heavy_load_scheduler.start()
        self._show_toast("Showing selected photos only" if self.selected_view_only else "Showing all photos")

    def _show_temporary_status(self, message: str, timeout: int = 1000):
        self.status_restore_timer.stop()
        self.status_message.emit(message, 0)
        self.status_restore_timer.start(timeout)
        
    def _show_toast(self, text: str, ms: int = 1500):
        window = self.window() or self.parent()
        show_toast = getattr(window, "_show_toast", None) if window else None
        if callable(show_toast):
            show_toast(text, ms)
        else:
            self.status_message.emit(text, ms)

    def export_selected(self):
        self.save_all_dirty_files()
        self.export_requested.emit()

    def set_export_enabled(self, enabled: bool):
        action = self.actions.get('export')
        if action:
            action.setEnabled(enabled)

    def _on_filmstrip_click(self, path: str):
        for i, p in enumerate(self.catalog.photos):
            if p.path == path:
                if self.idx == i: return
                self.idx = i
                self._show_current()
                break

    def _filmstrip_loader(self, path: str, target_h: int) -> Optional[QPixmap]:
        key = (path, target_h)
        pm = self._pm_thumb_cache.get(key)
        if pm is not None:
            return pm
        if self._get_pil_half_cached(path) is not None or self._get_pil_full_cached(path) is not None:
            self._enqueue_thumb(path, target_h, priority=-80)
        elif self._load_path is not None and path != self._load_path and not self.view.loading:
            with self._task_ready:
                if path in self._missing_embedded_thumbs:
                    if path not in self._load_failures:
                        self._enqueue_load(path, 'half', FILMSTRIP_LOAD_PRIORITY)
                elif not any((path, kind) in self._pending_tasks for kind in ('half', 'full')):
                    self._enqueue(FILMSTRIP_LOAD_PRIORITY, (path, 'extract_thumb', target_h),
                                  self._worker_extract_thumb, path, target_h, self._load_path)
        return None


    def _update_filmstrip(self, k_forward: int = 5, k_backward: int = 5):
        indices = self._active_indices()
        if not indices:
            self.filmstrip.set_items([])
            return
        current_pos = self._current_position(indices)
        if current_pos < 0:
            self.idx = indices[0]
            current_pos = 0
        if not self.catalog.photos:
            self.filmstrip.set_items([])
            return
        items = []
        start_back = max(0, current_pos - k_backward)
        for pos in range(start_back, current_pos):
            idx = indices[pos]
            ph = self.catalog.photos[idx]
            items.append({'path': ph.path, 'selected': ph.selected, 'current': False, 'rating': ph.rating, 'color_label': ph.color_label})

        phc = self.catalog.photos[self.idx]
        items.append({'path': phc.path, 'selected': phc.selected, 'current': True, 'rating': phc.rating, 'color_label': phc.color_label})

        end_forward = min(len(indices), current_pos + 1 + k_forward)
        for pos in range(current_pos + 1, end_forward):
            idx = indices[pos]
            ph = self.catalog.photos[idx]
            items.append({'path': ph.path, 'selected': ph.selected, 'current': False, 'rating': ph.rating, 'color_label': ph.color_label})

        self.filmstrip.set_items(items)

    @Slot(str, dict)
    def _on_meta_ready(self, path: str, meta: Dict[str, str]):
        self._meta_cache[path] = meta
        cur = self._current()
        if cur and cur.path == path:
            self._update_metadata(path)
    
    @Slot(object, dict)
    def _on_xmp_ready(self, photo: Photo, data: Dict):
        with photo.lock:
            if photo.xmp_loaded:
                return
            photo.xmp_loaded = True

            data = {name: value for name, value in data.items() if name not in photo.xmp_field_versions}
            rating_val = data.get('rating')
            label_val = data.get('color_label')
            selected_val = data.get('selected')

            rating_changed = rating_val is not None and photo.rating != rating_val
            label_changed = label_val is not None and photo.color_label != label_val
            previous_selected = photo.selected
            selected_changed = selected_val is not None and previous_selected != selected_val

            if rating_changed:
                photo.rating = rating_val
            if label_changed:
                photo.color_label = label_val
            if selected_changed:
                photo.selected = selected_val

            if not (rating_changed or label_changed or selected_changed):
                return

            current_selected = photo.selected

        photo_index = self.catalog.photos.index(photo)
        if selected_changed:
            self._apply_selection_change(previous_selected, current_selected)
        previous_index = self.idx
        self._update_view_after_selection_change(photo_index)

        if self.idx != previous_index:
            self._show_current()
        else:
            cur = self._current()
            if cur is photo:
                self.view.set_selected(current_selected)
            self._update_filmstrip()
        self._update_selected_badge_fast()

        if selected_changed:
            self.autosave_timer.start(1500)
        
    def _refresh_statusbar(self):
        if self.status_restore_timer.isActive(): return
        p = self._current()
        if not p: return
        indices = self._active_indices()
        total = len(indices) if indices else len(self.catalog.photos)
        pos = self._current_position(indices)
        current_num = (pos + 1) if pos >= 0 else (self.idx + 1)
        total_sel = self._selected_count
        self.badge_selected.setText(f"Selected: {total_sel}")
        view_scope = "sel" if self.selected_view_only else "all"
        msg = f"[{current_num}/{total} {view_scope}]  Selected: {total_sel}  {os.path.basename(p.path)}  |  workers: {self._num_workers}"
        self.status_message.emit(msg, 0)

    def _show_current(self):
        self._update_view_after_selection_change(self.idx)
        indices = self._active_indices()
        if not indices:
            self.meta_left.setText("")
            self.view.setText("No images")
            self.filmstrip.set_items([])
            self._refresh_statusbar()
            return
        pos = self._current_position(indices)
        if pos < 0:
            self.idx = indices[0]
            pos = 0
        p = self._current()
        if not p:
            self.meta_left.setText("")
            self.view.setText("No images")
            self.filmstrip.set_items([])
            self._refresh_statusbar()
            return

        with self._task_ready:
            photo_changed = self._load_path != p.path
            if photo_changed:
                previous = self._last_preview_index
                if previous is not None and previous != self.idx:
                    self._preview_direction = 1 if self.idx > previous else -1
                self._last_preview_index = self.idx
                for key, preview in self._running_previews.items():
                    if key[0] != p.path:
                        preview.priority = None
                for key, (priority, _) in list(self._pending_tasks.items()):
                    if priority == FILMSTRIP_LOAD_PRIORITY:
                        del self._pending_tasks[key]
                for kind in ('half', 'full'):
                    key = (self._load_path, kind)
                    pending = self._pending_tasks.get(key)
                    if pending is not None and pending[0] is not None:
                        del self._pending_tasks[key]
                self._load_path = p.path
                self._task_ready.notify_all()
            pil_half = self._get_pil_half_cached(p.path)
            pil_full = self._get_pil_full_cached(p.path)
            if pil_half is None and pil_full is None:
                self._enqueue_load(p.path, 'half', -110)

        start = max(0, pos - 5)
        end = min(len(indices), pos + 6)
        for i in range(start, end):
            photo_index = indices[i]
            visiblePhoto = self.catalog.photos[photo_index]
            self._load_xmp_if_needed(visiblePhoto)

        self.view.set_selected(p.selected)
        self._refresh_statusbar()
        self._update_filmstrip(k_forward=5, k_backward=5)

        area = self.view.contentsRect(); dpr = self.view.devicePixelRatioF()
        target_size = QSize(int(area.width() * dpr), int(area.height() * dpr))
        self.view.set_pils(pil_full, pil_half)
        full_fit = self.view._fit_uses_full()
        pixmap = self._get_resized_pixmap(p.path, target_size, full_fit)

        if pixmap:
            self.view.set_rendered_pixmap(pixmap, full_fit); self.view.set_loading(False)
        elif pil_half or pil_full:
            self.view.set_rendered_pixmap(None); self.view.set_loading(False)
            self._enqueue_build_resized_pixmap(p.path, target_size, -99, full_fit)
        else:
            self.view.set_rendered_pixmap(None); self.view.set_loading(True)

        self.view.set_fit()
        self._update_metadata(p.path)
        if photo_changed:
            self._cancel_full_delay_timer()
            if pil_half:
                self._start_full_delay_timer(p.path)
        if photo_changed or not pil_half or pixmap:
            self._heavy_load_scheduler.start()

    @Slot(str, str)
    def _on_loaded(self, path: str, kind: str):
        _plog(f"[SLOT] _on_loaded received for path={os.path.basename(path)}, kind={kind}")
        if self._get_pil_full_cached(path) or self._get_pil_half_cached(path):
            self._load_failures.discard(path)
        cur = self._current(); is_current = (cur and cur.path == path)
        if is_current:
            self.view.set_pils(self._get_pil_full_cached(path), self._get_pil_half_cached(path))
            full_fit = self.view._fit_uses_full()
            if self.view._mode == 'fit' and (kind == 'half' or full_fit):
                area = self.view.contentsRect(); dpr = self.view.devicePixelRatioF()
                target_size = QSize(int(area.width() * dpr), int(area.height() * dpr))
                self._enqueue_build_resized_pixmap(path, target_size, -99, full_fit)
            if kind == 'half' and (self.view._pil_half is not None or path in self._load_failures):
                self._start_full_delay_timer(path)
            elif self._get_pil_full_cached(path) is not None:
                self._cancel_full_delay_timer()
            if self.view.loading: self.view.set_loading(False)
            else: self.view.update()
            self._update_metadata(path)
        self._refresh_statusbar(); self.filmstrip.update()

    @Slot(str, str)
    def _on_load_failed(self, path: str, kind: str):
        cur = self._current()
        if cur and cur.path == path:
            self.view.set_loading(False)
        if path in self._load_failures:
            return
        self._load_failures.add(path)
        if kind == 'full' and self._get_pil_half_cached(path) is not None:
            self._show_toast(f"Could not decode full-resolution RAW for {os.path.basename(path)}", 2000)
        else:
            self._show_toast(f"Failed to load image: {os.path.basename(path)}", 2000)

    @Slot(str, bool)
    def _on_xmp_saved(self, path: str, needs_save: bool):
        if needs_save and not self._loader_stop:
            self.autosave_timer.start(1500)
        self._refresh_statusbar()
        cur = self._current()
        if cur and cur.path == path:
            self._update_metadata(path)
        self.status_message.emit(f"Metadata saved for {os.path.basename(path)}", 2000)

    @Slot(str)
    def _on_xmp_save_failed(self, path: str):
        self.status_message.emit(f"Failed to save metadata for {os.path.basename(path)}", 3000)
        self._show_toast(f"Failed to save metadata: {os.path.basename(path)}", 2000)

    @Slot(str, QSize, object, bool)
    def _on_resized_pixmap_ready(self, path: str, size: QSize, qimg_obj, full: bool):
        _plog(f"[SLOT] _on_resized_pixmap_ready received for path={os.path.basename(path)}")
        if qimg_obj is None:
            return

        try:
            qimg: QImage = qimg_obj
            dpr = self.view.devicePixelRatioF()
            qimg.setDevicePixelRatio(dpr)
            pm = QPixmap.fromImage(qimg, Qt.NoFormatConversion)
        except Exception as e:
            print(f"Error converting QImage to QPixmap for {path}: {e}")
            return

        self._put_resized_pixmap(path, size, pm, full)
        cur = self._current()
        if cur and cur.path == path and self.view._mode == 'fit' and full == self.view._fit_uses_full():
            self.view.set_rendered_pixmap(pm, full)
            self.view.set_loading(False)
            self._update_metadata(path)


    @Slot(str, int, object)
    def _on_thumb_ready(self, path: str, target_h: int, pil_small_obj):
        if pil_small_obj is None: return
        key = (path, target_h)
        pm_new = QPixmap.fromImage(ImageQt.ImageQt(pil_small_obj.convert('RGB')))
        
        if key in self._pm_thumb_cache:
            self._pm_thumb_cache.pop(key, None)
        self._pm_thumb_cache[key] = pm_new
        
        while len(self._pm_thumb_cache) > self._pm_thumb_limit:
            try:
                oldest_key = next(iter(self._pm_thumb_cache))
            except StopIteration:
                break
            self._pm_thumb_cache.pop(oldest_key, None)

        self.filmstrip.update()

    def _is_user_hot(self, ms=300.0) -> bool:
        return (time.monotonic() - self._last_input_ts) * 1000.0 < ms

    def _schedule_heavy_load(self):
        _plog(f"User input settled. Scheduling heavy load for index {self.idx}.")
        self._schedule_loading_plan_fire()

    def _apply_task_plan(self, path: str, plan: List[Tuple[int, Tuple, Callable[..., None], Tuple]]):
        with self._task_ready:
            self._load_plan_path = path
            planned = {key: priority for priority, key, _, _ in plan}
            for key, preview in self._running_previews.items():
                if key[0] != path:
                    preview.priority = planned.get(key)
            preserve = {(path, 'half'), (path, 'full')}
            preserve.update(key for key in self._pending_tasks if key[0] == path
                            and key[1] in ('resized_pixmap', 'resized_full_pixmap'))
            preserve.update(key for key, (priority, _) in self._pending_tasks.items()
                            if priority == FILMSTRIP_LOAD_PRIORITY)
            self._flush_queue(preserve_keys=preserve)
            for priority, key, fn, args in plan:
                self._enqueue(priority, key, fn, *args)

    def _schedule_loading_plan_fire(self):
        cur = self._current()
        indices = self._active_indices()
        position = self._current_position(indices)
        if not cur or position < 0:
            self._flush_queue(preserve_keys=set())
            return
        cur_path = cur.path; total = len(self.catalog.photos)

        area = self.view.contentsRect(); dpr = self.view.devicePixelRatioF()
        target_size = QSize(int(area.width() * dpr), int(area.height() * dpr))

        plan: List[Tuple[int, Tuple, Callable[..., None], Tuple]] = []

        def plan_load(path: str, kind: str, priority: int):
            plan.append((priority, (path, kind), self._worker_entry, (path, kind)))

        def plan_xmp(photo: Photo, priority: int):
            if not photo.xmp_loaded:
                plan.append((priority, (photo.path, 'xmp'), self._worker_read_xmp, (photo,)))

        def plan_resized(path: str, size: QSize, priority: int):
            if self._get_resized_pixmap(path, size) is not None:
                return
            plan.append(
                (
                    priority,
                    (path, 'resized_pixmap', size.width(), size.height()),
                    self._worker_build_resized_pixmap,
                    (path, size),
                )
            )

        if self._get_pil_half_cached(cur_path) is None and self._get_pil_full_cached(cur_path) is None:
            plan_load(cur_path, 'half', -100)

        plan_xmp(cur, -95)

        neighbors = (
            self.catalog.photos[indices[j]]
            for direction, count in ((self._preview_direction, 10), (-self._preview_direction, 3))
            for distance in range(1, count + 1)
            if 0 <= (j := position + direction * distance) < len(indices)
        )
        for rank, photo in enumerate(neighbors, 1):
            priority = -60 + rank * 2
            plan_xmp(photo, priority)
            if self._get_pil_half_cached(photo.path) is not None:
                plan_resized(photo.path, target_size, priority + 1)
            else:
                plan_load(photo.path, 'half', priority)

        neighbors_full: list[tuple[str,int]] = []
        for d in range(1, 5 + 1):
            j = self.idx + d
            if j < total: neighbors_full.append((self.catalog.photos[j].path, d))
        for d in range(1, 2 + 1):
            j = self.idx - d
            if j >= 0: neighbors_full.append((self.catalog.photos[j].path, d))
        neighbors_full.sort(key=lambda x: x[1])

        FULL_BASE = -40
        for pth, d in neighbors_full:
            if pth.lower().endswith('.cr3'):
                continue
            if self._get_pil_full_cached(pth) is None:
                plan_load(pth, 'full', FULL_BASE + d)

        self._apply_task_plan(cur_path, plan)

    def _start_full_delay_timer(self, path: str):
        if self._get_pil_full_cached(path) is not None or self._full_wait_target == path:
            return
        self._full_wait_target = path
        self._full_delay_timer.start()

    def _cancel_full_delay_timer(self):
        self._full_delay_timer.stop(); self._full_wait_target = None

    def _on_full_delay_fire(self):
        cur = self._current()
        if not cur or cur.path != self._full_wait_target:
            return
        if self._is_user_hot():
            self._full_delay_timer.start()
            return
        self._full_wait_target = None
        if self._get_pil_full_cached(cur.path) is None:
            self._enqueue_load(cur.path, 'full', -90)

    def _request_current_full(self):
        cur = self._current()
        if cur and self._get_pil_full_cached(cur.path) is None:
            self._cancel_full_delay_timer()
            self._enqueue_load(cur.path, 'full', -105)

    def _load_selections(self):
        total = len(self.catalog.photos)
        if total == 0:
            return
        self._selected_indices = None

        if os.path.exists(self.selections_path):
            try:
                with open(self.selections_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                selected_set = set(data.get('selected_paths', []))
                for p in self.catalog.photos:
                    p.selected = (p.path in selected_set)
            except Exception:
                pass
            finally:
                self._recalculate_selected_count()
                self._update_selected_badge_fast()
            return

        app = QApplication.instance()
        progress = None
        if app:
            parent = app.activeWindow()
            progress = QProgressDialog("Reading XMP sidecars…", "", 0, total, parent)
            progress.setCancelButton(None)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.setValue(0)
            progress.show()
            QApplication.processEvents()

        selected_paths: List[str] = []
        for idx, photo in enumerate(self.catalog.photos, start=1):
            data = read_xmp_sidecar(photo.path)
            rating_val = data.get('rating') if data else None
            label_val = data.get('color_label') if data else None
            selected_val = data.get('selected') if data else None

            with photo.lock:
                photo.xmp_loaded = True
                if rating_val is not None:
                    photo.rating = rating_val
                if label_val is not None:
                    photo.color_label = label_val
                if selected_val is not None:
                    photo.selected = selected_val

            if photo.selected:
                selected_paths.append(photo.path)

            if progress:
                progress.setValue(idx)
                QApplication.processEvents()

        if progress:
            progress.close()

        self._selected_count = len(selected_paths)
        self._update_selected_badge_fast()

        data = {
            'root': self.catalog.root,
            'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'selected_paths': selected_paths,
        }
        try:
            with open(self.selections_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error creating selections.json: {e}")

    def save_all_dirty_files(self, wait: bool = False):
        """Save all in-memory changes (selections.json and XMP) to disk."""
        if QThread.currentThread() != self.thread():
            connection_type = Qt.BlockingQueuedConnection if wait else Qt.QueuedConnection
            QMetaObject.invokeMethod(
                self,
                "save_all_dirty_files",
                connection_type,
                Q_ARG(bool, wait),
            )
            return

        self.autosave_timer.stop()
        if wait:
            with self._task_ready:
                writing = [photo for photo in self.catalog.photos if photo.saving_version is not None]
                self._task_ready.wait_for(lambda: all(photo.saving_version is None for photo in writing))

        selected_paths = [p.path for p in self.catalog.photos if p.selected]
        data = {'root': self.catalog.root, 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'selected_paths': selected_paths}
        try:
            with open(self.selections_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving selections.json: {e}")

        tasks: List[Tuple[Photo, Dict, int]] = []
        for photo in self.catalog.photos:
            with photo.lock:
                if photo.version == photo.saved_version or photo.saving_version is not None:
                    continue
                data_to_write = {
                    name: getattr(photo, name) for name, edited_version in photo.xmp_field_versions.items()
                    if edited_version > photo.saved_version
                }
                version = photo.version
                photo.saving_version = version
            tasks.append((photo, data_to_write, version))

        if not tasks:
            return

        def _write_task_with_cleanup(path, data, photo_obj, version):
            success = False
            try:
                success = bool(write_xmp_sidecar(path, data))
            except Exception as e:
                print(f"Unexpected error saving XMP for {os.path.basename(path)}: {e}")
                success = False
            finally:
                with photo_obj.lock:
                    if success:
                        photo_obj.saved_version = version
                    photo_obj.saving_version = None
                    needs_save = photo_obj.version != photo_obj.saved_version
                if success:
                    self.signals.xmp_saved.emit(path, needs_save)
                else:
                    self.signals.xmp_save_failed.emit(path)

        setattr(_write_task_with_cleanup, "_srp_metadata_save", True)

        for photo, payload, version in tasks:
            self._post_task(20, _write_task_with_cleanup, photo.path, payload, photo, version)

        self._show_temporary_status(f"Auto-saved metadata for {len(tasks)} photos.", 2000)

        if wait:
            with self._task_ready:
                self._task_ready.wait_for(lambda: all(photo.saving_version is None for photo, _, _ in tasks))

    @Slot()
    def _cleanup_qt_objects(self):
        try:
            self.autosave_timer.stop()
        except Exception:
            pass
        try:
            self.autosave_interval_timer.stop()
        except Exception:
            pass
        try:
            app = QApplication.instance()
            if app:
                app.removeEventFilter(self)
        except Exception:
            pass

    @Slot()
    def _finish_cleanup_on_gui(self):
        with self._task_ready:
            self._flush_queue()
            for preview in self._running_previews.values():
                preview.priority = None
                if preview.cancellable and not preview.cancelled:
                    preview.token.cancel()
        self.save_all_dirty_files(wait=True)
        with self._task_ready:
            self._task_ready.wait_for(lambda: not self._taskq and not self._running_tasks)
            self._loader_stop = True
            self._task_ready.notify_all()
        try:
            for t in self._loader_threads:
                t.join(timeout=0.5)
        except Exception:
            pass

    def cleanup(self):
        if QThread.currentThread() == self.thread():
            self._cleanup_qt_objects()
            self._finish_cleanup_on_gui()
            return

        QMetaObject.invokeMethod(self, "_cleanup_qt_objects", Qt.BlockingQueuedConnection)
        QMetaObject.invokeMethod(self, "_finish_cleanup_on_gui", Qt.BlockingQueuedConnection)

              
class KeySequenceEdit(QLineEdit):
    _active_capture_widget: Optional['KeySequenceEdit'] = None
    _collected_keys: List[str] = []  # Store multiple keys

    def __init__(self, key_sequence_str: str, parent=None):
        super().__init__(key_sequence_str, parent)
        self.setPlaceholderText("Click to set a new shortcut")
        self._is_capturing = False

    @classmethod
    def active_capture_widget(cls) -> Optional['KeySequenceEdit']:
        widget = cls._active_capture_widget
        if widget is not None and widget.is_hotkey_capture_active():
            return widget
        return None

    def is_hotkey_capture_active(self) -> bool:
        return self._is_capturing

    def _enter_capture_mode(self):
        if self._is_capturing:
            return
        self.setText("")
        self.setPlaceholderText("Press keys, then Enter to confirm or Escape to cancel...")
        self._is_capturing = True
        self._collected_keys = []  # Reset collected keys
        KeySequenceEdit._active_capture_widget = self
        try:
            self.grabKeyboard()
        except Exception:
            pass

    def _exit_capture_mode(self):
        if not self._is_capturing:
            return
        self._is_capturing = False
        self._collected_keys = []  # Clear collected keys
        if KeySequenceEdit._active_capture_widget is self:
            KeySequenceEdit._active_capture_widget = None
        try:
            self.releaseKeyboard()
        except Exception:
            pass
        self.setPlaceholderText("Click to set a new shortcut")

    def mousePressEvent(self, event: QEvent):
        self._enter_capture_mode()
        super().mousePressEvent(event)

    def focusOutEvent(self, event: QEvent):
        self._exit_capture_mode()
        super().focusOutEvent(event)

    def keyPressEvent(self, event: QEvent):
        if not self._is_capturing:
            super().keyPressEvent(event)
            return

        key = event.key()
        
        if key in (Qt.Key_unknown, Qt.Key_Control, Qt.Key_Shift, Qt.Key_Alt, Qt.Key_Meta):
            return

        # Exit on Escape (cancel) or Enter (confirm)
        if key == Qt.Key_Escape:
            self.setText("")  # Clear on cancel
            self._exit_capture_mode()
            return
        if key == Qt.Key_Return or key == Qt.Key_Enter:
            self._exit_capture_mode()
            return

        key_sequence = QKeySequence(event.keyCombination())
        text = key_sequence.toString(QKeySequence.NativeText)

        if not text:
            # Some platforms fail to produce a key combination string for
            # plain number keys (e.g. keypad digits). Try again with just the
            # key code and finally fall back to the text representation so
            # that numeric shortcuts can be captured reliably.
            fallback_sequence = QKeySequence(event.key())
            text = fallback_sequence.toString(QKeySequence.NativeText)

        if not text:
            text = event.text() or ""

        if not text:
            return

        # Add to collected keys and update display
        if text not in self._collected_keys:  # Avoid duplicates
            self._collected_keys.append(text)
            self.setText(", ".join(self._collected_keys))
        
        # Don't exit capture mode - keep collecting keys
        # User must press Enter/Escape or click outside to finish
        event.accept()

    def keyReleaseEvent(self, event: QEvent):
        if self._is_capturing:
            event.accept()
class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.settings = settings
        self.hotkey_edits: Dict[str, 'KeySequenceEdit'] = {}
        self._parent_window = parent  # Store parent for accessing toast method

        main_layout = QVBoxLayout(self)
        
        general_group = QGroupBox("General")
        form_layout = QFormLayout()
        self.autosave_spinbox = QSpinBox()
        self.autosave_spinbox.setRange(1, 60)
        self.autosave_spinbox.setValue(self.settings.autosave_interval_min)
        self.autosave_spinbox.setSuffix(" minute(s)")
        form_layout.addRow("Autosave Interval:", self.autosave_spinbox)
        
        self.raw_output_folder_edit = QLineEdit(self.settings.raw_output_folder_name)
        form_layout.addRow("Raw Output Folder Name:", self.raw_output_folder_edit)

        self.jpeg_output_folder_edit = QLineEdit(self.settings.jpeg_output_folder_name)
        form_layout.addRow("JPEG Output Folder Name:", self.jpeg_output_folder_edit)
        
        general_group.setLayout(form_layout)
        main_layout.addWidget(general_group)

        hotkey_group = QGroupBox("Hotkeys")
        hotkey_layout = QGridLayout()
        hotkey_layout.setHorizontalSpacing(12)
        hotkey_layout.setVerticalSpacing(8)

        hotkey_labels = {
            'next': 'Next Image:',
            'prev': 'Previous Image:',
            'toggle_select': 'Toggle Select:',
            'unselect': 'Unselect Image:',
            'toggle_zebra': 'Toggle Zebra/Histogram:',
            'toggle_hdr': 'Toggle Faux HDR Preview:',
            'toggle_selected_view': 'Show Selected Only:',
            'rate_1': '1★ Rating:',
            'rate_2': '2★ Rating:',
            'rate_3': '3★ Rating:',
            'rate_4': '4★ Rating:',
            'rate_5': '5★ Rating:',
            'label_red': 'Label Red:',
            'label_yellow': 'Label Yellow:',
            'label_green': 'Label Green:',
            'label_blue': 'Label Blue:',
            'label_purple': 'Label Purple:',
            # 'save': 'Save Selections:',
            'export': 'Save Progress:',
            'help': 'Show Help:',
            'quit': 'Quit Application:'
        }

        hotkey_entries: List[Tuple[str, QLabel, KeySequenceEdit]] = []
        for action, default_value in DEFAULT_HOTKEYS.items():
            key_sequence_str = self.settings.hotkeys.get(action, default_value)
            fallback_label = hotkey_labels.get(action, f"{action.replace('_', ' ').title()}:")
            label_text, is_rich = _styled_hotkey_label(action, fallback_label)
            label = QLabel()
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            accessible_label = fallback_label.rstrip(':')
            label.setAccessibleName(accessible_label)
            label.setToolTip(accessible_label)
            if is_rich:
                label.setTextFormat(Qt.RichText)
            label.setText(label_text)
            edit = KeySequenceEdit(key_sequence_str)
            hotkey_entries.append((action, label, edit))

        for action in self.settings.hotkeys.keys():
            if action in DEFAULT_HOTKEYS:
                continue
            key_sequence_str = self.settings.hotkeys.get(action, '')
            fallback_label = f"{action.replace('_', ' ').title()}:"
            label_text, is_rich = _styled_hotkey_label(action, fallback_label)
            label = QLabel()
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            accessible_label = fallback_label.rstrip(':')
            label.setAccessibleName(accessible_label)
            label.setToolTip(accessible_label)
            if is_rich:
                label.setTextFormat(Qt.RichText)
            label.setText(label_text)
            edit = KeySequenceEdit(key_sequence_str)
            hotkey_entries.append((action, label, edit))

        columns = 2
        rows_per_column = max(1, (len(hotkey_entries) + columns - 1) // columns)
        for index, (action, label, edit) in enumerate(hotkey_entries):
            column = index // rows_per_column
            row = index % rows_per_column
            base_col = column * 2
            hotkey_layout.addWidget(label, row, base_col)
            hotkey_layout.addWidget(edit, row, base_col + 1)
            self.hotkey_edits[action] = edit
            
            # Connect to check for conflicts when editing finishes
            edit.editingFinished.connect(
                lambda action=action: self._check_hotkey_conflicts(action)
            )
            edit.textChanged.connect(lambda text, action=action: self._on_hotkey_changed(action, text))

        for column in range(columns):
            hotkey_layout.setColumnStretch(column * 2, 0)
            hotkey_layout.setColumnStretch(column * 2 + 1, 1)

        hotkey_group.setLayout(hotkey_layout)
        main_layout.addWidget(hotkey_group)


        restore_button = QPushButton("Restore Default Hotkeys")
        restore_button.setObjectName("SecondaryButton")
        restore_button.setStyleSheet(f"""
            QPushButton#SecondaryButton {{
                background-color: {theme_color('bg.surface')};
                color: {theme_color('text.secondary')};
                border: 1px solid {theme_color('border.default')};
                border-radius: 4px;
                padding: 8px 16px;
            }}
            QPushButton#SecondaryButton:hover {{
                background-color: {theme_color('bg.elevated')};
            }}
            QPushButton#SecondaryButton:pressed {{
                background-color: {theme_color('bg.base')};
            }}
        """)
        restore_button.clicked.connect(self.restore_defaults)
        main_layout.addWidget(restore_button)
        
        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        self.button_box.accepted.connect(self.accept)
        main_layout.addWidget(self.button_box)

    def _on_hotkey_changed(self, action: str, text: str):
        """Real-time conflict checking as user types"""
        if not text:
            # Clear any warning styling when field is empty
            edit = self.hotkey_edits.get(action)
            if edit:
                edit.setStyleSheet("")
                edit.setToolTip("")
            return
            
        # Check if this shortcut conflicts with other actions
        conflicting_action = self._find_conflicting_action(action, text)
        if conflicting_action:
            # Show conflict warning but don't clear the field yet
            # Let the user decide what to do
            edit = self.hotkey_edits.get(action)
            if edit:
                edit.setStyleSheet("QLineEdit { background-color: #5c3c3c; border: 1px solid #ff5f5f; }")  # Red background
                conflict_label = conflicting_action.replace('_', ' ').title()
                edit.setToolTip(f"Conflicts with '{conflict_label}'")
        else:
            # Clear any warning styling if no conflict
            edit = self.hotkey_edits.get(action)
            if edit:
                edit.setStyleSheet("")
                edit.setToolTip("")

    def _check_hotkey_conflicts(self, current_action: str):
        """Check for conflicts when editing is finished"""
        current_edit = self.hotkey_edits.get(current_action)
        if not current_edit:
            return
            
        current_keys = current_edit.text().strip()
        if not current_keys:
            # Clear styling when empty
            current_edit.setStyleSheet("")
            current_edit.setToolTip("")
            return
            
        # Find conflicts
        conflicting_action = self._find_conflicting_action(current_action, current_keys)
        if conflicting_action:
            # Show toast message about conflict
            self._show_conflict_toast(current_action, conflicting_action, current_keys)
            # Clear the conflicting shortcut
            current_edit.setText("")
            current_edit.setStyleSheet("")
            current_edit.setToolTip("")

    def _find_conflicting_action(self, current_action: str, keys: str) -> Optional[str]:
        """Find if the given keys conflict with any other action"""
        # Split the keys by comma and normalize
        current_key_list = [k.strip() for k in keys.split(',') if k.strip()]
        
        for action, edit in self.hotkey_edits.items():
            if action == current_action:
                continue
                
            other_keys = edit.text().strip()
            if not other_keys:
                continue
                
            # Check for any overlap between key lists
            other_key_list = [k.strip() for k in other_keys.split(',') if k.strip()]
            
            # Check if any key appears in both lists
            for key in current_key_list:
                if key in other_key_list:
                    return action
                    
        return None

    def _show_conflict_toast(self, action1: str, action2: str, keys: str):
        """Show a toast message about shortcut conflict"""
        action2_label = action2.replace('_', ' ').title()
        msg = f"Shortcut '{keys}' conflicts with '{action2_label}'"
        # Try to use parent's toast method if available
        if hasattr(self._parent_window, '_show_toast'):
            self._parent_window._show_toast(msg, 3000)
        else:
            # Fallback to message box if no toast available
            QMessageBox.warning(self, "Shortcut Conflict", msg)

    def restore_defaults(self):
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle("Restore Defaults")
        msg.setText("Are you sure you want to restore all hotkeys to their default values?")

        restore_btn = msg.addButton("Restore", QMessageBox.AcceptRole)
        cancel_btn  = msg.addButton("Cancel",  QMessageBox.RejectRole)

        # Cancel을 덜 강조
        cancel_btn.setObjectName("GhostButton")
        cancel_btn.setAutoDefault(False)
        cancel_btn.setDefault(False)
        cancel_btn.setStyleSheet(f"""
            QPushButton#GhostButton {{
                background-color: {theme_color('bg.surface')};
                color: {theme_color('text.secondary')};
                border: 1px solid {theme_color('border.default')};
                border-radius: 4px;
                padding: 6px 12px;
            }}
            QPushButton#GhostButton:hover {{
                background-color: {theme_color('bg.elevated')};
            }}
            QPushButton#GhostButton:pressed {{
                background-color: {theme_color('bg.base')};
            }}
        """)

        # Restore를 기본값으로
        restore_btn.setDefault(True)
        restore_btn.setAutoDefault(True)

        msg.exec()

        if msg.clickedButton() is restore_btn:
            for action, default_value in DEFAULT_HOTKEYS.items():
                if action in self.hotkey_edits:
                    self.hotkey_edits[action].setText(default_value)
                    
    def accept(self):
        self.settings.autosave_interval_min = self.autosave_spinbox.value()
        self.settings.raw_output_folder_name = self.raw_output_folder_edit.text() or '_selected_raw'
        self.settings.jpeg_output_folder_name = self.jpeg_output_folder_edit.text() or '_selected_jpeg'
        
        for action, edit in self.hotkey_edits.items():
            self.settings.hotkeys[action] = edit.text()
        
        super().accept()
class CompletionDialog(QDialog):
    def __init__(self, title: str,
                selected_count: int,
                raw_path: str, dest_raw_count: int,
                jpeg_path: str, dest_jpeg_count: int,
                parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(560)

        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        layout = QVBoxLayout(self)
        layout.setContentsMargins(25, 25, 25, 25)
        layout.setSpacing(16)

        title_label = QLabel(title)
        f = title_label.font(); f.setPointSize(18); f.setBold(True); title_label.setFont(f)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        group = QGroupBox("Summary")
        form = QFormLayout(); form.setSpacing(10); form.setLabelAlignment(Qt.AlignRight)

        sel_lbl = QLabel(f"<b>{selected_count}</b> selected")
        sel_lbl.setTextFormat(Qt.RichText)
        form.addRow("Selected:", sel_lbl)

        raw_row = QLabel(f"<b>{dest_raw_count}</b> files  |  <i>{_h(raw_path)}</i>")
        raw_row.setTextFormat(Qt.RichText)
        raw_row.setWordWrap(True)
        form.addRow("RAW:", raw_row)

        if dest_jpeg_count > 0:
            jpg_row = QLabel(f"<b>{dest_jpeg_count}</b> files  |  <i>{_h(jpeg_path)}</i>")
            jpg_row.setTextFormat(Qt.RichText)
            jpg_row.setWordWrap(True)
            form.addRow("JPEG:", jpg_row)

        group.setLayout(form)
        layout.addWidget(group)

        btn_row = QHBoxLayout()
        open_raw_btn = QPushButton("Open RAW Folder")
        open_raw_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(raw_path)))
        btn_row.addWidget(open_raw_btn)

        if dest_jpeg_count > 0:
            open_jpg_btn = QPushButton("Open JPEG Folder")
            open_jpg_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(jpeg_path)))
            btn_row.addWidget(open_jpg_btn)

        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        layout.addStretch(1)

        btns = QDialogButtonBox(QDialogButtonBox.Ok)
        btns.accepted.connect(self.accept)
        btns.setCenterButtons(True)
        layout.addWidget(btns)


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget, app_data_path: str):
        super().__init__(parent)
        self.setWindowTitle("About simple raw picker")
        self.setModal(True)
        self.setMinimumWidth(460)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)

        app = QApplication.instance()
        font_family = getattr(app, "_custom_font_family", "Arial") if app else "Arial"

        title = QLabel(self)
        title.setAlignment(Qt.AlignCenter)
        title_font = QFont(font_family, 25)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setText(
            f"simple <span style=\"color:{theme_color('accent.super')}\">raw</span> picker"
        )
        title.setTextFormat(Qt.RichText)

        tagline = QLabel("fast, simple, free, RAW.", self)
        tagline.setAlignment(Qt.AlignCenter)
        tagline_font = QFont(font_family, 12)
        tagline.setFont(tagline_font)
        tagline.setStyleSheet(f"color:{theme_color('text.secondary')};")

        version_label = QLabel(f"Version {CURRENT_VERSION}", self)
        version_label.setAlignment(Qt.AlignCenter)
        version_label.setStyleSheet(f"color:{theme_color('text.tertiary')}; font-size:9pt;")

        header = QWidget(self)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(6)
        header_layout.addWidget(title)
        header_layout.addWidget(tagline)
        header_layout.addWidget(version_label)
        layout.addWidget(header)

        highlight_card = QFrame(self)
        highlight_card.setObjectName("HighlightCard")
        highlight_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        highlight_card.setStyleSheet(
            f"#HighlightCard {{"
            f"    background-color: {theme_color('bg.surface')};"
            f"    border: 1px solid {theme_color('border.default')};"
            "    border-radius: 12px;"
            "}"
        )
        highlight_layout = QVBoxLayout(highlight_card)
        highlight_layout.setContentsMargins(18, 16, 18, 18)
        highlight_layout.setSpacing(10)

        highlight_title = QLabel("Contacts", highlight_card)
        highlight_title.setAlignment(Qt.AlignLeft)
        highlight_title.setStyleSheet(
            f"color:{theme_color('accent.primary')}; font-size:11pt; font-weight:600; letter-spacing:0.4px; background-color: transparent;"
        )
        highlight_layout.addWidget(highlight_title)
        
        highlight_layout.setSpacing(10)

        email_label = QLabel(
            '<a href="mailto:superhoy0509@gmail.com">superhoy0509@gmail.com</a>',
            highlight_card,
        )
        email_label.setTextFormat(Qt.RichText)
        email_label.setOpenExternalLinks(True)
        email_label.setStyleSheet(
            f"color:{theme_color('text.primary')}; font-size:10pt; background-color: transparent;"
        )
        highlight_layout.addWidget(email_label)
        
        support = QLabel(
            '<a href="https://recu3125.com/simplerawpicker/donate">Support the developer</a>',
            highlight_card,
        )
        support.setAlignment(Qt.AlignLeft)
        support.setTextFormat(Qt.RichText)
        support.setOpenExternalLinks(True)
        support.setStyleSheet(
            f"color:{theme_color('accent.primary')}; font-size:10pt; background-color: transparent;"
        )
        highlight_layout.addWidget(support)


        feedback_label = QLabel(
            '<a href="https://recu3125.com/simplerawpicker/feedback">Bug reports & feedback form</a>',
            highlight_card,
        )
        feedback_label.setTextFormat(Qt.RichText)
        feedback_label.setOpenExternalLinks(True)
        feedback_label.setStyleSheet(
            f"color:{theme_color('text.primary')}; font-size:10pt; background-color: transparent;"
        )
        highlight_layout.addWidget(feedback_label)

        layout.addWidget(highlight_card)

        layout.addSpacing(6)

        open_source_section = QFrame(self)
        open_source_section.setObjectName("OpenSourceCard")
        open_source_section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        os_layout = QVBoxLayout(open_source_section)
        os_layout.setContentsMargins(18, 12, 18, 16)
        os_layout.setSpacing(6)
        open_source_section.setStyleSheet(
            f"#OpenSourceCard {{"
            f"    background-color: {theme_color('bg.surface')};"
            f"    border: 1px solid {theme_color('border.default')};"
            "    border-radius: 10px;"
            "}"
        )
        header = QLabel("Open source components", open_source_section)
        header.setAlignment(Qt.AlignLeft)
        header.setStyleSheet(
            f"color:{theme_color('text.tertiary')}; font-size:9pt; font-weight:500; letter-spacing:0.6px; background-color: transparent;"
        )
        os_layout.addWidget(header)

        oss_entries = [
            ("PySide6 (Qt for Python)", "https://www.qt.io/qt-for-python"),
            ("FlashRaw (MIT or Apache-2.0)", "https://github.com/ybouane/flashraw"),
            ("Pillow", "https://python-pillow.org"),
            ("NumPy", "https://numpy.org"),
            ("psutil", "https://github.com/giampaolo/psutil"),
            ("piexif", "https://github.com/hMatoba/Piexif"),
            ("Gantari typeface","https://github.com/google/fonts/tree/main/ofl/gantari"),
        ]

        oss_links = ", ".join(
            [
                f"<a style=\"color:{theme_color('text.secondary')}; text-decoration:none;\" href=\"{url}\">{name}</a>"
                for name, url in oss_entries
            ]
        )

        oss_label = QLabel(oss_links, open_source_section)
        oss_label.setTextFormat(Qt.RichText)
        oss_label.setOpenExternalLinks(True)
        oss_label.setWordWrap(True)
        oss_label.setStyleSheet(
            f"color:{theme_color('text.secondary')}; font-size:9pt; background-color: transparent;"
        )
        os_layout.addWidget(oss_label)

        if getattr(sys, 'frozen', False):
            notices_path = Path(sys.executable).parent / 'licenses'
            if notices_path.is_dir():
                notices_url = QUrl.fromLocalFile(str(notices_path)).toString()
                notices_label = QLabel(f'<a href="{_h(notices_url)}">Installed license notices</a>', open_source_section)
                notices_label.setOpenExternalLinks(True)
                notices_label.setStyleSheet(oss_label.styleSheet())
                os_layout.addWidget(notices_label)

        layout.addWidget(open_source_section)

        if app_data_path:
            path_label = QLabel(
                f"App data location: <span style=\"color:{theme_color('text.secondary')}\">{_h(app_data_path)}</span>",
                self,
            )
            path_label.setTextFormat(Qt.RichText)
            path_label.setWordWrap(True)
            path_label.setStyleSheet(
                f"color:{theme_color('text.tertiary')}; font-size:9pt; background-color: transparent;"
            )
            layout.addWidget(path_label)


        author_label = QLabel(
            'Made by <a href="https://recu3125.com/">recu3125</a>',
            self,
        )
        author_label.setAlignment(Qt.AlignLeft)
        author_label.setTextFormat(Qt.RichText)
        author_label.setOpenExternalLinks(True)
        author_label.setStyleSheet(
            f"color:{theme_color('text.secondary')}; font-size:10pt; background-color: transparent;"
        )
        layout.addWidget(author_label)

        layout.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

class WelcomeWidget(QWidget):
    folder_selected = Signal(str)

    GAP_TITLE_BTN    = 36
    GAP_CENTER_BOTTOM= 36
    CONTAINER_W      = 560
    FOOTER_MARGIN_TOP= 16

    def __init__(self, on_select_folder, recent_folders: List[str], parent=None):
        super().__init__(parent)
        self.on_select_folder = on_select_folder

        accent_primary = theme_color('accent.primary')
        accent_super = theme_color('accent.super')
        accent_hover = theme_color('accent.hover')
        accent_active = theme_color('accent.active')
        text_on_accent = theme_color('text.on_accent')
        text_tertiary = theme_color('text.tertiary')
        border_default = theme_color('border.default')

        root_h = QHBoxLayout(self)
        root_h.setContentsMargins(0, 0, 0, 0); root_h.setSpacing(0); root_h.setAlignment(Qt.AlignCenter)

        col = QWidget(self); col.setFixedWidth(self.CONTAINER_W)
        root_h.addWidget(col, 0, Qt.AlignCenter)

        v = QVBoxLayout(col); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        self._column_layout = v

        self._sp_top = QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Fixed)
        v.addItem(self._sp_top)

        self.center_group = QWidget(col)
        cg = QVBoxLayout(self.center_group); cg.setContentsMargins(0, 0, 0, 0); cg.setSpacing(0); cg.setAlignment(Qt.AlignHCenter)
        app = QApplication.instance()
        font_family = getattr(app, "_custom_font_family", "Arial")

        tf = QFont(font_family, 40); tf.setBold(True)

        self.title_row = QWidget(self.center_group)
        title_layout = QHBoxLayout(self.title_row)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(12)
        title_layout.setAlignment(Qt.AlignCenter)

        def _make_title_label(text: str, color: str) -> QLabel:
            lbl = QLabel(text, self.title_row)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFont(tf)
            lbl.setStyleSheet(f"color:{color};")
            return lbl

        text_primary = theme_color('text.primary')

        self.title_simple = _make_title_label("simple", text_primary)
        self.title_raw = _make_title_label("raw", accent_super)
        self.title_picker = _make_title_label("picker", text_primary)

        raw_glow = QGraphicsDropShadowEffect(self.title_raw)
        raw_glow.setBlurRadius(36)
        raw_glow.setOffset(0, 0)
        raw_glow_color = theme_qcolor('accent.primary')
        raw_glow_color.setAlpha(100)
        raw_glow.setColor(raw_glow_color)
        self.title_raw.setGraphicsEffect(raw_glow)

        title_layout.addWidget(self.title_simple)
        title_layout.addWidget(self.title_raw)
        title_layout.addWidget(self.title_picker)

        cg.addWidget(self.title_row, 0, Qt.AlignHCenter)

        cg.addSpacing(self.GAP_TITLE_BTN)

        self.select_btn = QPushButton("Select Folder to Start", self.center_group)
        self.select_btn.setObjectName("WelcomeButton")
        self.select_btn.setMinimumHeight(56)
        self.select_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.select_btn.setCursor(Qt.PointingHandCursor)
        self.select_btn.clicked.connect(on_select_folder)
        self.select_btn.setStyleSheet(f"""
            QPushButton#WelcomeButton {{
                background-color: {accent_primary};
                border: 1px solid {accent_hover};
                color: {text_on_accent};
                font-size: 12pt;
                font-weight: bold;
                padding: 12px 18px;
                border-radius: 10px;
                margin-bottom: 20px;
            }}
            QPushButton#WelcomeButton:hover {{ background-color: {accent_hover}; }}
            QPushButton#WelcomeButton:pressed {{ background-color: {accent_active}; }}
        """)
        shadow = QGraphicsDropShadowEffect(self); shadow.setBlurRadius(36); shadow.setOffset(0, 0)
        shadow_color = theme_qcolor('accent.super')
        shadow_color.setAlpha(30)
        shadow.setColor(shadow_color)
        self.select_btn.setGraphicsEffect(shadow)
        cg.addWidget(self.select_btn, 0, Qt.AlignHCenter)

        v.addWidget(self.center_group, 0, Qt.AlignHCenter)

        self._sp_middle = QSpacerItem(
            0, self.GAP_CENTER_BOTTOM, QSizePolicy.Minimum, QSizePolicy.Expanding
        )
        v.addItem(self._sp_middle)

        self.bottom_section = QWidget(col)
        bl = QVBoxLayout(self.bottom_section); bl.setContentsMargins(0, 0, 0, 20); bl.setSpacing(0)

        divider = QFrame(self.bottom_section)
        divider.setFrameShape(QFrame.HLine); divider.setFrameShadow(QFrame.Sunken)
        divider.setStyleSheet(
            f"background-color:{border_default}; color:{border_default};"
        ); divider.setFixedHeight(2)
        bl.addWidget(divider)

        bl.addSpacing(10)

        self.recent_header = QLabel("Recent Folders", self.bottom_section)
        self.recent_header.setAlignment(Qt.AlignLeft)
        hf = QFont(font_family, 10); hf.setLetterSpacing(QFont.PercentageSpacing, 102)
        self.recent_header.setFont(hf); self.recent_header.setStyleSheet(
            f"color:{text_tertiary};"
        )
        bl.addWidget(self.recent_header)
        bl.addSpacing(10)

        self.recent_container = QWidget(self.bottom_section)
        self.recent_layout = QVBoxLayout(self.recent_container); self.recent_layout.setContentsMargins(0, 0, 0, 0); self.recent_layout.setSpacing(6)
        bl.addWidget(self.recent_container, 0, Qt.AlignTop)

        support = QLabel('<a href="https://recu3125.com/simplerawpicker/donate">Support the developer♡</a>', self.bottom_section)
        support.setOpenExternalLinks(True); support.setAlignment(Qt.AlignCenter)
        support.setStyleSheet(
            f"QLabel {{ color:{accent_primary}; font-size:10pt; margin-top:{self.FOOTER_MARGIN_TOP}px; }}"
        )

        bl.addStretch(1)
        bl.addWidget(support, 0, Qt.AlignBottom)

        v.addWidget(self.bottom_section, 0)

        self.update_recent_folders(recent_folders)
        QTimer.singleShot(0, self._reflow)

    def _reflow(self):
        if self._column_layout is None or not self.isVisible():
            return

        total_h = max(0, self.height())
        if total_h == 0:
            return

        def _block_height(widget: QWidget) -> int:
            hint = widget.sizeHint().height()
            layout = widget.layout()
            if layout is not None:
                hint = max(hint, layout.sizeHint().height())
            return max(hint, widget.height(), widget.minimumSizeHint().height())

        gh = _block_height(self.center_group)
        bh = _block_height(self.bottom_section)
        gap_min = self.GAP_CENTER_BOTTOM if self.bottom_section.isVisible() else 0

        available = max(0, total_h - (gh + bh))

        if available == 0:
            top = middle = 0.0
        else:
            # Ideal centered placement before enforcing the minimum gap.
            top_center = max(0.0, (total_h - gh) / 2.0)
            gap_center = max(0.0, (total_h - gh) / 2.0 - bh)

            if gap_center >= gap_min:
                top = min(top_center, float(available))
                middle = max(0.0, available - top)
            else:
                if available <= gap_min:
                    top = 0.0
                    middle = float(available)
                else:
                    middle = float(gap_min)
                    top = float(available) - middle

        top_h = int(round(top))
        middle_h = int(round(middle))

        if top_h < 0:
            top_h = 0
        if middle_h < 0:
            middle_h = 0

        self._sp_top.changeSize(0, top_h, QSizePolicy.Minimum, QSizePolicy.Fixed if top_h else QSizePolicy.Minimum)
        self._sp_middle.changeSize(0, middle_h, QSizePolicy.Minimum, QSizePolicy.Expanding)

        self._column_layout.invalidate()
        self._column_layout.activate()

    def resizeEvent(self, e):
        super().resizeEvent(e); self._reflow()

    def _make_recent_row(self, display_text: str, full_path: str) -> QWidget:
        row = QWidget(self.bottom_section)
        hl = QHBoxLayout(row); hl.setContentsMargins(0, 0, 0, 0); hl.setSpacing(8)

        dot = QLabel(row); dot.setFixedSize(8, 8)
        dot.setStyleSheet(
            f"background:{theme_color('text.tertiary')}; border-radius:4px;"
        )
        hl.addWidget(dot, 0, Qt.AlignVCenter)

        btn = QPushButton(display_text, row)
        btn.setObjectName("RecentButton"); btn.setFlat(True)
        btn.setMinimumHeight(30); btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setToolTip(full_path); btn.setFocusPolicy(Qt.NoFocus)
        btn.clicked.connect(lambda _=False, p=full_path: self.folder_selected.emit(p))
        btn.setStyleSheet(f"""
            QPushButton#RecentButton {{
                background: {theme_color('bg.surface')};
                color: {theme_color('text.secondary')};
                border: 1px solid {theme_color('border.default')};
                padding: 6px 10px;
                border-radius: 8px;
                text-align: left;
            }}
            QPushButton#RecentButton:hover {{ background: {theme_color('bg.elevated')}; border-color: {theme_color('border.default')}; }}
            QPushButton#RecentButton:pressed {{ background: {theme_color('bg.base')}; }}
        """)
        hl.addWidget(btn, 1)
        return row

    def update_recent_folders(self, folders: List[str]):
        while self.recent_layout.count():
            it = self.recent_layout.takeAt(0)
            w = it.widget()
            if w: w.deleteLater()

        valid = [f for f in folders if os.path.isdir(f)][:3]
        if valid:
            for p in valid:
                name = os.path.basename(os.path.normpath(p)) or p
                self.recent_layout.addWidget(self._make_recent_row(name, p))
            self.recent_header.setVisible(True); self.recent_container.setVisible(True)
        else:
            self.recent_header.setVisible(False); self.recent_container.setVisible(False)

        QTimer.singleShot(0, self._reflow)


class _ExportCleanupWorker(QObject):
    finished = Signal(object)
    error = Signal(str, str)

    def __init__(self, task: Callable[[ExportResult], Optional[ExportResult]], result: ExportResult):
        super().__init__()
        self._task = task
        self._result = result

    @Slot()
    def run(self):
        try:
            finalized = self._task(self._result)
            if finalized is None:
                finalized = self._result
            self.finished.emit(finalized)
        except Exception as exc:
            details = traceback.format_exc()
            message = f"Finalizing export failed: {exc}"
            self.error.emit(message, details)


class AppWindow(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.setWindowTitle("simple raw picker")
        self.resize(1200, 800)
        self.args = args
        self.settings = AppSettings()
        self.has_seen_tutorial = False
        self.culling_widget: Optional[CullingWidget] = None
        self._export_thread: Optional[QThread] = None
        self._export_worker: Optional[ExportWorker] = None
        self._export_progress_dialog: Optional[QProgressDialog] = None
        self._export_in_progress = False
        self._export_finalizer: Optional[Callable[[ExportResult], Optional[ExportResult]]] = None
        self._export_finalizer_message: Optional[str] = None
        self._export_finalizing = False
        self._export_success_callback: Optional[Callable[[ExportResult], None]] = None
        self._export_error_callback: Optional[Callable[[str], None]] = None
        self._export_cancel_callback: Optional[Callable[[], None]] = None
        self._cleanup_thread: Optional[QThread] = None
        self._cleanup_worker: Optional[_ExportCleanupWorker] = None
        self._pending_culling_teardown: Optional[CullingWidget] = None
        self._pending_update_notice: Optional[Tuple[str, str, str]] = None

        self.app_data_path = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        os.makedirs(self.app_data_path, exist_ok=True)
        self.app_state_file = os.path.join(self.app_data_path, "app_state.json")
        self.recent_folders = []
        self._load_app_state()

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.stack.currentChanged.connect(self._update_help_shortcut_enabled_state)
        self._help_shortcuts: List[QShortcut] = []

        self.welcome_screen = WelcomeWidget(
            on_select_folder=self.select_folder,
            recent_folders=self.recent_folders
        )
        self.welcome_screen.folder_selected.connect(self.start_culling_session)
        self.stack.addWidget(self.welcome_screen)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

        self._create_toolbar()
        self.update_toolbar_state(is_culling=False)
        self._refresh_help_shortcuts()
        QTimer.singleShot(200, self._show_help_if_first_time)

    @Slot(str, str, str)
    def show_update_notice(
        self,
        title: str,
        body: str,
        links_json: str,
    ) -> None:
        links_json = links_json or "[]"

        try:
            raw_links = json.loads(links_json)
        except (TypeError, json.JSONDecodeError):
            raw_links = []

        links: List[Tuple[str, str]] = []
        seen: Set[Tuple[str, str]] = set()
        if isinstance(raw_links, list):
            for entry in raw_links:
                text: Optional[str] = None
                url: Optional[str] = None
                if isinstance(entry, dict):
                    maybe_text = entry.get("text")
                    maybe_url = entry.get("url")
                    text = maybe_text if isinstance(maybe_text, str) else None
                    url = maybe_url if isinstance(maybe_url, str) else None
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    maybe_text, maybe_url = entry[0], entry[1]
                    text = maybe_text if isinstance(maybe_text, str) else None
                    url = maybe_url if isinstance(maybe_url, str) else None

                if not text or not url:
                    continue

                normalized = (text.strip(), url.strip())
                if not normalized[0] or not normalized[1]:
                    continue
                if normalized in seen:
                    continue
                seen.add(normalized)
                links.append(normalized)

        try:
            if not self.isVisible():
                self._pending_update_notice = (
                    title,
                    body,
                    json.dumps(links, ensure_ascii=False),
                )
                QTimer.singleShot(150, self._maybe_show_pending_update_notice)
                return
        except RuntimeError:
            return

        self._pending_update_notice = None
        dialog = UpdateNoticeDialog(title, body, links, self)
        dialog.exec()

    def _maybe_show_pending_update_notice(self) -> None:
        if not self._pending_update_notice:
            return

        payload = self._pending_update_notice
        self._pending_update_notice = None
        if payload is None:
            return

        title, body, links_json = payload
        self.show_update_notice(title, body, links_json)

    def _load_app_state(self):
        try:
            with open(self.app_state_file, 'r', encoding='utf-8') as f:
                state = json.load(f)
                self.recent_folders = state.get("recent_folders", [])
                self.has_seen_tutorial = bool(state.get("has_seen_tutorial", False))
        except (FileNotFoundError, json.JSONDecodeError):
            self.recent_folders = []
            self.has_seen_tutorial = False

    def _save_app_state(self):
        try:
            state = {
                "recent_folders": self.recent_folders,
                "has_seen_tutorial": self.has_seen_tutorial,
            }
            with open(self.app_state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            print(f"Error saving app state: {e}")

    def _create_toolbar(self):
        self.toolbar = QToolBar("Main Toolbar")
        self.addToolBar(self.toolbar)

        self.act_select_folder = QAction("Select Folder", self)
        self.act_select_folder.triggered.connect(self.select_folder)
        self.toolbar.addAction(self.act_select_folder)

        self.act_settings = QAction("Settings", self)
        self.act_settings.triggered.connect(self.open_settings)
        self.toolbar.addAction(self.act_settings)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.toolbar.addWidget(spacer)

        self.act_help = QAction("Help", self)
        self.act_help.triggered.connect(self.open_help)
        self.toolbar.addAction(self.act_help)

        self.act_about = QAction("About", self)
        self.act_about.triggered.connect(self.open_about)
        self.toolbar.addAction(self.act_about)

        self.act_complete = QAction("Complete", self)
        self.act_complete.triggered.connect(self.complete_culling)
        self.toolbar.addAction(self.act_complete)

    def _refresh_help_shortcuts(self):
        for shortcut in getattr(self, "_help_shortcuts", []):
            try:
                shortcut.activated.disconnect(self._handle_help_shortcut)
            except (TypeError, RuntimeError):
                pass
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._help_shortcuts = []

        sequence_str = (self.settings.hotkeys.get('help') if self.settings else "") or ""
        sequences = [s.strip() for s in sequence_str.split(',') if s.strip()]
        for seq in sequences:
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(self._handle_help_shortcut)
            self._help_shortcuts.append(shortcut)

        self._update_help_shortcut_enabled_state()

    def _handle_help_shortcut(self):
        if self.stack.currentWidget() is self.welcome_screen:
            self.open_help()

    def _update_help_shortcut_enabled_state(self):
        enabled = self.stack.currentWidget() is self.welcome_screen
        for shortcut in getattr(self, "_help_shortcuts", []):
            shortcut.setEnabled(enabled)

    def update_toolbar_state(self, is_culling: bool):
        self.act_settings.setEnabled(True)
        self.act_complete.setEnabled(is_culling)

    def _set_export_ui_enabled(self, enabled: bool):
        if self.culling_widget:
            self.culling_widget.set_export_enabled(enabled)
        self.act_complete.setEnabled(enabled and bool(self.culling_widget))

    def select_folder(self):
        root = QFileDialog.getExistingDirectory(self, "Select Photo Folder")
        if root:
            self.start_culling_session(root)

    def select_folder_from_arg(self, path):
        if os.path.isdir(path):
            self.start_culling_session(path)
        else:
            QMessageBox.warning(self, "Invalid Folder", f"The provided path is not a valid directory:\n{path}")

    def start_culling_session(self, root):
        if self.culling_widget:
            self.culling_widget.cleanup()
            self.stack.removeWidget(self.culling_widget)
            self.culling_widget.deleteLater()

        if root in self.recent_folders:
            self.recent_folders.remove(root)
        self.recent_folders.insert(0, root)
        self.recent_folders = self.recent_folders[:5]
        self._save_app_state()

        self.culling_widget = CullingWidget(
            root=root,
            settings=self.settings,
            workers=self.args.workers,
            parent=self
        )
        self.culling_widget.status_message.connect(self.status.showMessage)
        self.culling_widget.export_requested.connect(self.handle_export)
        self.stack.addWidget(self.culling_widget)
        self.stack.setCurrentWidget(self.culling_widget)
        if not self.has_seen_tutorial:
            QTimer.singleShot(200, self._show_first_time_tutorial)
        self.update_toolbar_state(is_culling=True)

    def open_settings(self):
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec():
            if self.culling_widget:
                self.culling_widget.update_settings()
            self._refresh_help_shortcuts()
            self.status.showMessage("Settings updated.", 2000)
            
    def show_help_dialog(self, parent: Optional[QWidget] = None):
        dialog = HotkeyDialog(parent or self, self.settings.hotkeys)
        dialog.exec()

    def open_help(self):
        self.show_help_dialog()

    def open_about(self):
        dialog = AboutDialog(self, self.app_data_path)
        dialog.exec()

    def _show_first_time_tutorial(self):
        if not self.culling_widget:
            return
        self._show_help_if_first_time()

    def _show_help_if_first_time(self):
        if self.has_seen_tutorial:
            return
        self.show_help_dialog()
        self.has_seen_tutorial = True
        self._save_app_state()

    def _perform_export(
        self,
        on_success: Callable[[ExportResult], None],
        *,
        on_error: Optional[Callable[[str], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        finalize: Optional[Callable[[ExportResult], Optional[ExportResult]]] = None,
        finalize_message: Optional[str] = None,
    ) -> bool:
        if self._export_in_progress:
            self._show_toast("Export already in progress.", 2000)
            return False

        if not self.culling_widget:
            if on_error:
                on_error("No active culling session.")
            else:
                self._show_toast("No active culling session.", 2000)
            return False

        cw = self.culling_widget
        cw.save_all_dirty_files(wait=True)

        selected_raw_paths = [p.path for p in cw.catalog.photos if p.selected]

        orphan_deletions = detect_orphan_sync_deletions(
            cw.catalog.root,
            selected_raw_paths,
            self.settings.raw_output_folder_name,
            self.settings.jpeg_output_folder_name,
        )

        if orphan_deletions:
            def _pretty_name(path: str) -> str:
                try:
                    return os.path.relpath(path, cw.catalog.root)
                except Exception:
                    return os.path.basename(path)

            max_preview = 10
            preview_lines = [f"• {_pretty_name(p)}" for p in orphan_deletions[:max_preview]]
            remaining = len(orphan_deletions) - max_preview
            if remaining > 0:
                preview_lines.append(f"… and {remaining} more")

            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setWindowTitle("Resolve leftover exports")
            msg_box.setText(
                "Some exported files are no longer selected, and matching originals were not found in the working folder. "
                "Before they are removed from the export folders, choose how you want to handle them."
            )
            msg_box.setInformativeText(
                "Review the list below and choose an action before continuing with the export:\n\n"
                + "\n".join(preview_lines)
            )
            msg_box.setStandardButtons(QMessageBox.NoButton)
            move_btn = msg_box.addButton("Move to temp and continue", QMessageBox.AcceptRole)
            delete_btn = msg_box.addButton("Delete and continue", QMessageBox.DestructiveRole)
            cancel_btn = msg_box.addButton(QMessageBox.Cancel)
            msg_box.setDefaultButton(move_btn)
            msg_box.setEscapeButton(cancel_btn)
            msg_box.exec()

            clicked = msg_box.clickedButton()
            if clicked is cancel_btn or clicked is None:
                return False

            if clicked is move_btn:
                try:
                    relocate_paths_to_temp_subfolders(
                        orphan_deletions,
                        os.path.join(cw.catalog.root, self.settings.raw_output_folder_name),
                        os.path.join(cw.catalog.root, self.settings.jpeg_output_folder_name),
                    )
                except Exception as exc:
                    QMessageBox.critical(
                        self,
                        "Move failed",
                        "Could not move leftover export files to the temp folder:\n\n" + str(exc),
                    )
                    return False
                else:
                    self.status.showMessage(
                        f"Moved {len(orphan_deletions)} leftover file(s) to temp.",
                        4000,
                    )
            elif clicked is delete_btn:
                self.status.showMessage(
                    "Deleting leftover exports from the sync folders.",
                    4000,
                )
            else:
                return False

        worker = ExportWorker(
            root=cw.catalog.root,
            selected_raw_paths=selected_raw_paths,
            raw_output_folder_name=self.settings.raw_output_folder_name,
            jpeg_output_folder_name=self.settings.jpeg_output_folder_name,
        )

        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        dialog = QProgressDialog("Preparing export...", "Cancel", 0, 0, self)
        dialog.setWindowTitle("Exporting Selected Files")
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.setValue(0)
        dialog.setCancelButtonText("Cancel")

        dialog.canceled.connect(worker.request_cancel)

        self._export_in_progress = True
        self._export_worker = worker
        self._export_thread = thread
        self._export_progress_dialog = dialog
        self._export_success_callback = on_success
        self._export_error_callback = on_error
        self._export_cancel_callback = on_cancel
        self._export_finalizer = finalize
        self._export_finalizer_message = finalize_message
        self._export_finalizing = False

        worker.progress.connect(self._on_export_progress)
        worker.finished.connect(self._on_export_finished)
        worker.error.connect(self._on_export_error)
        worker.canceled.connect(self._on_export_canceled)

        self._set_export_ui_enabled(False)
        dialog.show()
        thread.start()
        return True

    def _on_export_progress(self, value: int, maximum: int, message: str):
        dialog = self._export_progress_dialog
        if not dialog or self._export_finalizing:
            return
        if maximum <= 0:
            dialog.setRange(0, 0)
        else:
            if dialog.maximum() != maximum or dialog.minimum() != 0:
                dialog.setRange(0, maximum)
            dialog.setValue(min(value, maximum))
        if message:
            dialog.setLabelText(message)

    def _finalize_export_state(self):
        dialog = self._export_progress_dialog
        if dialog:
            dialog.reset()
            dialog.close()
            dialog.deleteLater()
        self._export_progress_dialog = None

        worker = self._export_worker
        if worker:
            worker.deleteLater()
        self._export_worker = None

        thread = self._export_thread
        if thread:
            thread.quit()
            thread.wait()
            thread.deleteLater()
        self._export_thread = None

        self._set_export_ui_enabled(True)
        self._export_in_progress = False
        self._export_finalizer = None
        self._export_finalizer_message = None
        self._export_finalizing = False

    def _execute_export_finalizer(self, result: ExportResult) -> Optional[ExportResult]:
        finalizer = self._export_finalizer
        if not finalizer:
            return result

        dialog = self._export_progress_dialog
        self._export_finalizing = True
        if dialog:
            dialog.setRange(0, 0)
            if self._export_finalizer_message:
                dialog.setLabelText(self._export_finalizer_message)
            try:
                dialog.setCancelButton(None)
            except AttributeError:
                cancel_btn = dialog.findChild(QPushButton)
                if cancel_btn:
                    cancel_btn.setEnabled(False)
                    cancel_btn.hide()
            dialog.repaint()
            QApplication.processEvents()

        worker = _ExportCleanupWorker(finalizer, result)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_cleanup_worker_finished)
        worker.error.connect(self._on_cleanup_worker_error)
        worker.finished.connect(worker.deleteLater)
        worker.error.connect(worker.deleteLater)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(self._on_cleanup_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._cleanup_thread = thread
        self._cleanup_worker = worker
        thread.start()
        return None

    def _on_export_finished(self, result: ExportResult):
        finalized_result = self._execute_export_finalizer(result)
        if finalized_result is None:
            return

        self._complete_export_success(finalized_result)

    def _complete_export_success(self, finalized_result: ExportResult, *, finalize_state: bool = True):
        callback = self._export_success_callback
        if finalize_state:
            self._finalize_export_state()
        self._export_success_callback = None
        self._export_error_callback = None
        self._export_cancel_callback = None
        if callback:
            callback(finalized_result)

    def _on_cleanup_worker_finished(self, finalized_result: ExportResult):
        self._cleanup_worker = None
        self._export_finalizing = False
        self._finalize_export_state()
        self._teardown_culling_session_after_cleanup()
        self._complete_export_success(finalized_result, finalize_state=False)

    def _on_cleanup_worker_error(self, message: str, details: str):
        self._cleanup_worker = None
        self._pending_culling_teardown = None
        self._export_finalizing = False
        self._on_export_error(message, details)

    def _on_cleanup_thread_finished(self):
        self._cleanup_thread = None

    def _teardown_culling_session_after_cleanup(self):
        cw = self._pending_culling_teardown
        if cw:
            try:
                if self.stack.indexOf(cw) != -1:
                    self.stack.removeWidget(cw)
            except Exception:
                pass
            cw.deleteLater()
        self._pending_culling_teardown = None
        self.culling_widget = None

        self._load_app_state()
        self.welcome_screen.update_recent_folders(self.recent_folders)
        self.stack.setCurrentWidget(self.welcome_screen)
        self.update_toolbar_state(is_culling=False)
        self.status.clearMessage()

    def _on_export_error(self, message: str, details: str):
        print(f"[Export] Error: {message}\n{details}", file=sys.stderr)
        callback = self._export_error_callback
        self._finalize_export_state()
        self._export_success_callback = None
        self._export_error_callback = None
        self._export_cancel_callback = None
        if callback:
            callback(message)
        else:
            QMessageBox.critical(self, "Export Failed", message)

    def _on_export_canceled(self):
        callback = self._export_cancel_callback
        self._finalize_export_state()
        self._export_success_callback = None
        self._export_error_callback = None
        self._export_cancel_callback = None
        if callback:
            callback()
        else:
            self._show_toast("Export canceled.", 2000)

    def handle_export(self):
        def on_success(result: ExportResult):
            msg = (
                f"Sync complete · {result.selected_count} selected → "
                f"{result.dest_raw_count} RAW, {result.dest_jpeg_count} JPEG"
            )
            self._show_toast(msg, 1500)

        def on_error(message: str):
            QMessageBox.critical(self, "Export Failed", message)

        def on_cancel():
            self._show_toast("Export canceled.", 1500)

        self._perform_export(on_success, on_error=on_error, on_cancel=on_cancel)

    def complete_culling(self):
        def on_success(result: ExportResult):
            dlg = CompletionDialog(
                "Culling Complete",
                result.selected_count,
                result.raw_out_dir,
                result.dest_raw_count,
                result.jpeg_out_dir,
                result.dest_jpeg_count,
                self,
            )
            dlg.exec()

        def on_error(message: str):
            QMessageBox.critical(self, "Export Failed", message)

        def on_cancel():
            self._show_toast("Export canceled.", 1500)

        def finalize(result: ExportResult) -> ExportResult:
            cw = self.culling_widget
            if cw:
                self._pending_culling_teardown = cw
                cw.cleanup()
            return result

        self._perform_export(
            on_success,
            on_error=on_error,
            on_cancel=on_cancel,
            finalize=finalize,
            finalize_message="Cleaning up session...",
        )
    def _show_toast(self, text: str, ms: int = 1500):
        if not hasattr(self, "_toast_label"):
            self._toast_label = QLabel(self)
            self._toast_label.setObjectName("toastLabel")
            self._toast_label.setStyleSheet("""
                QLabel#toastLabel {
                    background: rgba(0,0,0,180);
                    color: %s;
                    border-radius: 8px;
                    padding: 10px 14px;
                    font-weight: 600;
                }
            """ % theme_color('text.primary'))
            self._toast_label.setAlignment(Qt.AlignCenter)
            self._toast_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self._toast_timer = QTimer(self)
            self._toast_timer.setSingleShot(True)
            self._toast_timer.timeout.connect(self._toast_label.hide)

        self._toast_label.setText(text)
        self._toast_label.adjustSize()

        w, h = self._toast_label.width(), self._toast_label.height()
        x = max(0, (self.width() - w) // 2)
        y = max(0, (self.height() - h) //2)
        self._toast_label.setGeometry(x, y, w, h)
        self._toast_label.raise_()
        self._toast_label.show()
        self._toast_timer.start(ms)
        
    def closeEvent(self, event):
        if self.culling_widget:
            self.culling_widget.cleanup()
        event.accept()


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    parts = version_str.strip().split('.') if isinstance(version_str, str) else []
    if not parts or any(not part.isdecimal() for part in parts):
        raise ValueError(f"Invalid version: {version_str!r}")
    numbers = [int(part) for part in parts]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


class UpdateNoticeDialog(QDialog):
    def __init__(
        self,
        title: str,
        body: str,
        links: Optional[List[Tuple[str, str]]],
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setMinimumWidth(460)
        self.setWindowTitle(title or "Update Available")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        heading_text = title or "Update Available"
        title_label = QLabel(heading_text, self)
        title_font = title_label.font()
        base_point = title_font.pointSize()
        if base_point > 0:
            title_font.setPointSize(int(max(base_point + 4, base_point * 1.4)))
        else:
            base_pixel = title_font.pixelSize()
            if base_pixel > 0:
                title_font.setPixelSize(int(max(base_pixel + 6, base_pixel * 1.4)))
            else:
                title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setWordWrap(True)
        layout.addWidget(title_label)

        body_label = QLabel(body or "", self)
        body_label.setWordWrap(True)
        layout.addWidget(body_label)

        normalized_links: List[Tuple[str, str]] = []
        seen_links: Set[Tuple[str, str]] = set()
        for link in links or []:
            if not isinstance(link, (list, tuple)) or len(link) < 2:
                continue
            text, url = link[0], link[1]
            if not isinstance(text, str) or not isinstance(url, str):
                continue
            text = text.strip()
            url = url.strip()
            if not text or not url:
                continue
            key = (text, url)
            if key in seen_links:
                continue
            seen_links.add(key)
            normalized_links.append(key)

        if normalized_links:
            links_container = QWidget(self)
            links_layout = QVBoxLayout(links_container)
            links_layout.setContentsMargins(0, 4, 0, 0)
            links_layout.setSpacing(4)

            for text, url in normalized_links:
                link_label = QLabel(
                    f'<a href="{_h(url)}">{_h(text)}</a>',
                    links_container,
                )
                link_label.setTextFormat(Qt.RichText)
                link_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
                link_label.setOpenExternalLinks(False)
                link_label.setCursor(Qt.PointingHandCursor)
                link_label.setWordWrap(True)

                link_label.linkActivated.connect(
                    lambda _=None, u=url: QDesktopServices.openUrl(QUrl(u))
                )
                links_layout.addWidget(link_label)

            layout.addWidget(links_container)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok, Qt.Horizontal, self)
        button_box.accepted.connect(self.accept)
        layout.addWidget(button_box)


def _check_for_updates(parent: QWidget):
    def _worker():
        try:
            with urllib.request.urlopen(MANIFEST_URL, timeout=10) as response:
                payload = response.read()
        except Exception:
            return

        try:
            manifest = json.loads(payload.decode('utf-8'))
        except Exception:
            return

        latest = manifest.get('latestVersion')
        if not latest:
            return

        try:
            latest_tuple = _parse_version_tuple(latest)
            current_tuple = _parse_version_tuple(CURRENT_VERSION)
        except ValueError:
            return

        if latest_tuple <= current_tuple:
            return

        notice = manifest.get('notice') or {}
        title = notice.get('title') or "Update Available"
        body = notice.get('body') or ""

        links: List[Dict[str, str]] = []
        seen_links: Set[Tuple[str, str]] = set()

        def _append_link(text: object, url: object) -> None:
            if not isinstance(text, str) or not isinstance(url, str):
                return
            text_value = text.strip()
            url_value = url.strip()
            if not text_value or not url_value:
                return
            key = (text_value, url_value)
            if key in seen_links:
                return
            seen_links.add(key)
            links.append({"text": text_value, "url": url_value})

        notice_links = notice.get('links')
        if isinstance(notice_links, list):
            for entry in notice_links:
                if isinstance(entry, dict):
                    _append_link(entry.get('text'), entry.get('url'))
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    _append_link(entry[0], entry[1])

        links_json = json.dumps(links, ensure_ascii=False)

        if isinstance(parent, QObject) and hasattr(parent, "show_update_notice"):
            QMetaObject.invokeMethod(
                parent,
                "show_update_notice",
                Qt.QueuedConnection,
                Q_ARG(str, title),
                Q_ARG(str, body),
                Q_ARG(str, links_json),
            )

    threading.Thread(target=_worker, daemon=True).start()

def main():
    parser = argparse.ArgumentParser(description='simple raw picker - A fast photo culling tool.')
    parser.add_argument('--version', action='version', version=CURRENT_VERSION)
    parser.add_argument('root', nargs='?', help='Path to the photo folder (optional)')
    parser.add_argument('--workers', type=int, default=None, help='Number of loader threads (default: CPU-1, max 8, min 2)')
    parser.add_argument('--profile', action='store_true', help='Enable performance profiling logs')
    args = parser.parse_args()

    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("simple-raw-picker")
    app.setApplicationName("simple-raw-picker")
    app.setApplicationVersion(CURRENT_VERSION)
    
    setattr(app, "_profile_enabled", bool(args.profile))

    resource_root = Path(__file__).resolve().parent
    if hasattr(sys, '_MEIPASS'):
        resource_root = Path(sys._MEIPASS)

    font_path = resource_root / "Gantari-Regular.ttf"

    if not font_path.exists():
        print(
            "Warning: Font file not found at '{}'. Ensure packaged builds include this resource.".format(
                font_path
            )
        )
        font_id = -1
    else:
        font_id = QFontDatabase.addApplicationFont(str(font_path))

    if font_id == -1:
        print(f"Warning: Could not load font '{font_path}'. Falling back to default.")
        setattr(app, "_custom_font_family", "Arial")
    else:
        font_families = QFontDatabase.applicationFontFamilies(font_id)
        if font_families:
            font_family = font_families[0]
            setattr(app, "_custom_font_family", font_family)
            default_font = QFont(font_family, 10) 
            app.setFont(default_font)
            print(f"Successfully loaded font '{font_family}'")
        else:
            print(f"Warning: Could not find font family in '{font_path}'.")
            setattr(app, "_custom_font_family", "Arial")

    app.setStyleSheet(f"""
        QWidget {{
            background-color: {theme_color('bg.base')};
            color: {theme_color('text.primary')};
        }}
        QMainWindow, QDialog {{
            background-color: {theme_color('bg.base')};
        }}
        QToolBar {{
            background: {theme_color('bg.surface')};
            border: none;
            padding: 2px;
        }}
        QToolBar QWidget {{
            background: transparent;
        }}
        QToolBar QToolButton {{
            color: {theme_color('text.primary')};
            background: transparent;
            padding: 6px;
            margin: 2px;
        }}
        QToolBar QToolButton:hover {{
            background: {theme_color('bg.elevated')};
            border-radius: 3px;
        }}
        QToolBar QToolButton:pressed {{
            background: {theme_color('accent.muted')};
        }}
        QStatusBar {{
            background: {theme_color('bg.surface')};
            color: {theme_color('text.secondary')};
        }}
        QGroupBox {{
            border: 1px solid {theme_color('border.default')};
            border-radius: 5px;
            margin-top: 1ex;
            font-weight: bold;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top center;
            padding: 0 3px;
        }}
        QPushButton {{
            background-color: {theme_color('accent.primary')};
            color: {theme_color('text.on_accent')};
            border: 1px solid {theme_color('accent.hover')};
            padding: 8px 16px;
            border-radius: 4px;
        }}
        QPushButton:hover {{
            background-color: {theme_color('accent.hover')};
        }}
        QPushButton:pressed {{
            background-color: {theme_color('accent.active')};
        }}
        QPushButton:disabled {{
            background-color: {theme_color('bg.surface')};
            color: {theme_color('text.tertiary')};
            border: 1px solid {theme_color('border.default')};
        }}
        QPushButton:focus {{
            outline: none;
        }}
        QLineEdit, QSpinBox {{
            background-color: {theme_color('bg.surface')};
            border: 1px solid {theme_color('border.default')};
            border-radius: 3px;
            padding: 5px;
            color: {theme_color('text.primary')};
        }}
        QLabel {{
            background-color: transparent;
        }}
        QLabel a {{
            color: {theme_color('accent.primary')};
            text-decoration: none;
        }}
        QMessageBox {{
            background-color: {theme_color('bg.surface')};
        }}
    """)


    win = AppWindow(args)
    win.show()

    QTimer.singleShot(0, lambda: _check_for_updates(win))

    if args.root:
        win.select_folder_from_arg(args.root)
    
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
