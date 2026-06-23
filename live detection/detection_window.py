"""
detection_window.py  ── v2.0  (UI IDENTICAL + Settings button added)
=====================================================================
UI changes vs original:
  ⚠️  ONE new button added to existing right_frame: "⚙ SETTINGS"
      (same style as existing buttons — blends into the existing toolbar)
      This opens the floating SettingsPanel — it does NOT change any layout.

Backend changes:
  • Uses detector_core v2.0 track_frame() (CLAHE + smoother + custom model)
  • CaptureThread + FrameBuffer (same as v1.0)
  • Accurate wall-clock FPS
  • Object count in status bar
  • Graceful error handling
"""

import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk

from detector_core import FrameBuffer, CaptureThread
from settings_panel import SettingsPanel


class DetectionWindow:
    def __init__(self, root, detector, username):
        """Initialize the detection window"""
        self.root = root
        self.detector = detector
        self.username = username
        self.is_running = False
        self.cap = None                        # kept for API compatibility
        self.camera_id = 0                     # Current selected camera

        # Threading pipeline
        self._frame_buffer = FrameBuffer()
        self._capture_thread = None

        # Settings panel (lazy-init)
        self._settings = SettingsPanel(root, detector, self)

        # Configure main window  ── UNCHANGED ──
        self.root.title("real Time Object Detection System - Live Detection")
        self.root.geometry("1200x750")
        self.root.configure(bg='#1a1a2e')
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.center_window()
        self.create_ui()

    def center_window(self):
        """Center the window on screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def create_ui(self):
        """Create the user interface  ── UNCHANGED (one button added) ──"""
        # Top bar  ── UNCHANGED ──
        top_bar = tk.Frame(self.root, bg='#16213e', height=70)
        top_bar.pack(fill=tk.X)
        top_bar.pack_propagate(False)

        # Left side — title + user  ── UNCHANGED ──
        left_frame = tk.Frame(top_bar, bg='#16213e')
        left_frame.pack(side=tk.LEFT, padx=20)

        title_label = tk.Label(left_frame, text="🎥 Real Time OBJECT DETECTION SYSTEM",
                               font=('Segoe UI', 16, 'bold'), bg='#16213e', fg='#e94560')
        title_label.pack(anchor=tk.W, pady=(10, 0))

        user_label = tk.Label(left_frame, text=f"👤 Logged in as: {self.username}",
                              font=('Segoe UI', 10), bg='#16213e', fg='#94a3b8')
        user_label.pack(anchor=tk.W, pady=(2, 0))

        # Right side — buttons  ── UNCHANGED, one new button appended ──
        right_frame = tk.Frame(top_bar, bg='#16213e')
        right_frame.pack(side=tk.RIGHT, padx=20)

        self.start_btn = tk.Button(right_frame, text="▶ START",
                                   command=self.start_detection,
                                   bg='#2ecc71', fg='white',
                                   font=('Segoe UI', 11, 'bold'),
                                   cursor='hand2', relief='flat',
                                   padx=20, pady=10, bd=0)
        self.start_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = tk.Button(right_frame, text="⏸ STOP",
                                  command=self.stop_detection,
                                  bg='#e74c3c', fg='white',
                                  font=('Segoe UI', 11, 'bold'),
                                  cursor='hand2', relief='flat',
                                  padx=20, pady=10, bd=0,
                                  state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        # ── NEW: Settings button (same style, same toolbar row) ──────────────
        settings_btn = tk.Button(right_frame, text="⚙ SETTINGS",
                                 command=self._settings.open,
                                 bg='#0f3460', fg='white',
                                 font=('Segoe UI', 11, 'bold'),
                                 cursor='hand2', relief='flat',
                                 padx=20, pady=10, bd=0)
        settings_btn.pack(side=tk.LEFT, padx=5)
        # ─────────────────────────────────────────────────────────────────────

        exit_btn = tk.Button(right_frame, text="✕ EXIT",
                             command=self.on_closing,
                             bg='#95a5a6', fg='white',
                             font=('Segoe UI', 11, 'bold'),
                             cursor='hand2', relief='flat',
                             padx=20, pady=10, bd=0)
        exit_btn.pack(side=tk.LEFT, padx=5)

        # Main content area  ── UNCHANGED ──
        content_frame = tk.Frame(self.root, bg='#1a1a2e')
        content_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=20)

        video_container = tk.Frame(content_frame, bg='#0f0f1e',
                                   highlightbackground='#0f3460',
                                   highlightthickness=3)
        video_container.pack(expand=True, fill=tk.BOTH)

        self.video_label = tk.Label(video_container, bg='#0f0f1e',
                                    text="📹\n\nCamera Feed\n\nPress START to begin detection",
                                    font=('Segoe UI', 18), fg='#64748b')
        self.video_label.pack(expand=True, fill=tk.BOTH)

        # Status bar  ── UNCHANGED layout ──
        status_bar = tk.Frame(self.root, bg='#16213e', height=40)
        status_bar.pack(fill=tk.X)
        status_bar.pack_propagate(False)

        self.status_label = tk.Label(status_bar, text="⚫ Status: Ready",
                                     font=('Segoe UI', 10), bg='#16213e', fg='#94a3b8')
        self.status_label.pack(side=tk.LEFT, padx=20, pady=10)

        # Object count (same row, left side)
        self.count_label = tk.Label(status_bar, text="Objects: 0",
                                    font=('Segoe UI', 10), bg='#16213e', fg='#e94560')
        self.count_label.pack(side=tk.LEFT, padx=20, pady=10)

        # Model name indicator (center of status bar)
        self.model_label = tk.Label(status_bar, text="",
                                    font=('Segoe UI', 9), bg='#16213e', fg='#64748b')
        self.model_label.pack(side=tk.LEFT, padx=10)

        self.fps_label = tk.Label(status_bar, text="FPS: 0",
                                  font=('Segoe UI', 10), bg='#16213e', fg='#94a3b8')
        self.fps_label.pack(side=tk.RIGHT, padx=20, pady=10)

        # Update model name label
        self._update_model_label()

        # Auto-start  ── UNCHANGED ──
        self.root.after(500, self.start_detection)

    # ── Model label helper ────────────────────────────────────────────────────

    def _update_model_label(self):
        """Show current model name in status bar (no layout change)."""
        try:
            info = self.detector.get_model_info()
            self.model_label.config(
                text=f"│  {info['model_name']}  ({info['device'].upper()})"
            )
        except Exception:
            pass
        # Re-check every 2 seconds (model may be hot-swapped)
        self.root.after(2000, self._update_model_label)

    # ── Detection Control ─────────────────────────────────────────────────────

    def start_detection(self):
        """Start camera and object detection"""
        if not self.is_running:
            self.is_running = True
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            self.status_label.config(text="🟢 Status: Detecting...", fg='#2ecc71')

            self._frame_buffer = FrameBuffer()
            self._capture_thread = CaptureThread(self.camera_id, self._frame_buffer)
            self._capture_thread.start()

            self.root.after(400, self.update_frame)

    def stop_detection(self):
        """Stop camera and detection"""
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_label.config(text="⚫ Status: Stopped", fg='#94a3b8')

        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.stop()
            self._capture_thread = None

        if self.cap:
            self.cap.release()
            self.cap = None

        self.video_label.config(image='',
                                text="📹\n\nCamera Stopped\n\nPress START to resume",
                                font=('Segoe UI', 18), fg='#64748b')
        self.count_label.config(text="Objects: 0")
        self.fps_label.config(text="FPS: 0")

    # ── Frame Update Loop ─────────────────────────────────────────────────────

    def update_frame(self):
        """
        Fetch latest frame → GPU inference → Tkinter render.
        Runs on the Tkinter main thread via root.after().
        """
        if not self.is_running:
            return

        frame = self._frame_buffer.read(timeout=0.05)
        if frame is None:
            self.root.after(10, self.update_frame)
            return

        try:
            # GPU inference (CLAHE + ByteTrack + temporal smoother)
            annotated_frame, fps, obj_count = self.detector.track_frame(frame)

            self.fps_label.config(text=f"FPS: {fps:.1f}")
            self.count_label.config(text=f"Objects: {obj_count}")

            # Convert for Tkinter  ── UNCHANGED logic ──
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]
            scale = min(1160 / w, 600 / h)
            frame_resized = cv2.resize(
                frame_rgb,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_LINEAR
            )

            img = Image.fromarray(frame_resized)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk, text='')

            self.root.after(10, self.update_frame)

        except Exception as e:
            print(f"[DetectionWindow] Frame error: {e}")
            self.root.after(100, self.update_frame)

    # ── Window Lifecycle ──────────────────────────────────────────────────────

    def on_closing(self):
        """Handle window closing"""
        if self.is_running:
            self.stop_detection()
        if self.cap:
            self.cap.release()
        self.detector.close()
        cv2.destroyAllWindows()
        self.root.destroy()

    def run(self):
        """Start the main loop"""
        self.root.mainloop()
