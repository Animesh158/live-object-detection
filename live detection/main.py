"""
Real-Time Object Detection & Recognition System
================================================
Deep Learning-powered object detection with:
- Login/Signup system
- Learn new objects
- Start/Stop/Settings/Exit controls
- Optimized for Lenovo LOQ & HP Victus
- YOLOv8 + OpenCV + SQLite
"""

import cv2
import tkinter as tk
from tkinter import messagebox
import threading
import os
import json
import sqlite3
import datetime
import numpy as np
from PIL import Image, ImageTk
import time
from login_gui import LoginWindow

# ─── Optional Imports (graceful fallback) ──────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    TORCH_AVAILABLE = False
    DEVICE = "cpu"

# ─── Constants ─────────────────────────────────────────────────────────────
DB_PATH = "detection_system.db"
CUSTOM_LABELS_PATH = "custom_labels.json"
MODEL_OPTIONS = {
    "YOLOv8n (Fast)":   "yolov8n.pt",
    "YOLOv8s (Balanced)": "yolov8s.pt",
    "YOLOv8m (Accurate)": "yolov8m.pt",
}

COLORS = {
    "bg":       "#0d0f14",
    "panel":    "#13161e",
    "accent":   "#00f5c4",
    "accent2":  "#7c3aed",
    "text":     "#e8eaf0",
    "muted":    "#4a5068",
    "danger":   "#ff4757",
    "warn":     "#ffa502",
    "success":  "#2ed573",
    "border":   "#1e2230",
    "btn_bg":   "#1a1d28",
}

# ─── Database Setup ─────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            label TEXT,
            confidence REAL,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_detection(username, label, confidence):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO detections (username, label, confidence, timestamp) VALUES (?,?,?,?)",
              (username, label, confidence, datetime.datetime.now().isoformat()))
    conn.commit()
    conn.close()

# ─── Custom Labels (Learned Objects) ───────────────────────────────────────
def load_custom_labels():
    if os.path.exists(CUSTOM_LABELS_PATH):
        with open(CUSTOM_LABELS_PATH, "r") as f:
            return json.load(f)
    return {}

def save_custom_labels(labels):
    with open(CUSTOM_LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN DETECTION APP
# ═══════════════════════════════════════════════════════════════════════════
class DetectionApp:
    def __init__(self, username):
        self.username = username
        self.running = False
        self.cap = None
        self.model = None
        self.model_name = "YOLOv8n (Fast)"
        self.custom_labels = load_custom_labels()
        self.confidence_thresh = 0.45
        self.camera_index = 0
        self.detect_thread = None
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.fps = 0
        self.detection_count = 0
        self.last_labels = []
        self.paused = False

        self.root = tk.Tk()
        self.root.title(f"Real Time Object Detection  —  {username}")
        self.root.geometry("1140x720")
        self.root.configure(bg=COLORS["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._exit)
        self._center()
        self._build_ui()
        self._load_model_async()
        self.root.mainloop()

    def _center(self):
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"+{(sw-1140)//2}+{(sh-720)//2}")

    # ── UI Construction ───────────────────────────────────────────────────
    def _build_ui(self):
        # Top bar
        topbar = tk.Frame(self.root, bg=COLORS["panel"], height=48)
        topbar.pack(fill="x")
        topbar.pack_propagate(False)
        tk.Label(topbar, text="⬡ Real Time Object Detection", font=("Courier", 13, "bold"),
                 bg=COLORS["panel"], fg=COLORS["accent"]).pack(side="left", padx=16)
        tk.Label(topbar, text=f"USER: {self.username.upper()}",
                 font=("Courier", 8), bg=COLORS["panel"],
                 fg=COLORS["muted"]).pack(side="left", padx=4)

        # Status indicator
        self.status_dot = tk.Label(topbar, text="●", font=("Courier", 14),
                                    bg=COLORS["panel"], fg=COLORS["muted"])
        self.status_dot.pack(side="right", padx=6)
        self.status_lbl = tk.Label(topbar, text="IDLE", font=("Courier", 8, "bold"),
                                    bg=COLORS["panel"], fg=COLORS["muted"])
        self.status_lbl.pack(side="right")

        # Main layout
        main = tk.Frame(self.root, bg=COLORS["bg"])
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # Left: camera feed
        left = tk.Frame(main, bg=COLORS["bg"])
        left.pack(side="left", fill="both", expand=True)

        cam_header = tk.Frame(left, bg=COLORS["bg"])
        cam_header.pack(fill="x", pady=(0, 4))
        tk.Label(cam_header, text="CAMERA FEED", font=("Courier", 8, "bold"),
                 bg=COLORS["bg"], fg=COLORS["muted"]).pack(side="left")
        self.fps_lbl = tk.Label(cam_header, text="FPS: —",
                                 font=("Courier", 8), bg=COLORS["bg"],
                                 fg=COLORS["accent"])
        self.fps_lbl.pack(side="right")

        self.canvas = tk.Canvas(left, bg="#080a0f", highlightthickness=1,
                                 highlightbackground=COLORS["border"])
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._canvas_w = 780
        self._canvas_h = 560
        self._draw_idle_screen()

        # Right panel
        right = tk.Frame(main, bg=COLORS["bg"], width=300)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        self._build_controls(right)
        self._build_detections_panel(right)
        self._build_settings_panel(right)

    def _build_controls(self, parent):
        frame = tk.LabelFrame(parent, text=" CONTROLS ", font=("Courier", 8),
                               bg=COLORS["bg"], fg=COLORS["muted"],
                               bd=1, relief="flat",
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        frame.pack(fill="x", pady=(0, 8))

        btn_data = [
            ("▶  START", self._start, COLORS["success"]),
            ("■  STOP",  self._stop,  COLORS["warn"]),
        ]
        for txt, cmd, col in btn_data:
            b = tk.Button(frame, text=txt, command=cmd, bg=col,
                          fg=COLORS["bg"], font=("Courier", 10, "bold"),
                          relief="flat", bd=0, cursor="hand2",
                          activebackground=COLORS["accent2"],
                          activeforeground="white")
            b.pack(fill="x", padx=8, pady=3, ipady=7)

        row = tk.Frame(frame, bg=COLORS["bg"])
        row.pack(fill="x", padx=8, pady=3)
        tk.Button(row, text="⚙ SETTINGS", command=self._open_settings,
                  bg=COLORS["btn_bg"], fg=COLORS["text"],
                  font=("Courier", 9, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(side="left", fill="x", expand=True,
                                       ipady=6, padx=(0, 3))
        tk.Button(row, text="✚ LEARN", command=self._learn_object,
                  bg=COLORS["accent2"], fg="white",
                  font=("Courier", 9, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(side="right", fill="x", expand=True,
                                       ipady=6)

        tk.Button(frame, text="✕  EXIT", command=self._exit,
                  bg=COLORS["danger"], fg="white",
                  font=("Courier", 10, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(fill="x", padx=8, pady=(3, 8), ipady=7)

    def _build_detections_panel(self, parent):
        frame = tk.LabelFrame(parent, text=" LIVE DETECTIONS ",
                               font=("Courier", 8), bg=COLORS["bg"],
                               fg=COLORS["muted"], bd=1, relief="flat",
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        frame.pack(fill="both", expand=True, pady=(0, 8))

        self.det_count_lbl = tk.Label(frame, text="Objects: 0",
                                       font=("Courier", 9, "bold"),
                                       bg=COLORS["bg"], fg=COLORS["accent"])
        self.det_count_lbl.pack(anchor="w", padx=8, pady=(4, 0))

        self.det_list = tk.Listbox(frame, bg=COLORS["panel"], fg=COLORS["text"],
                                    font=("Courier", 9), relief="flat",
                                    selectbackground=COLORS["accent2"],
                                    highlightthickness=0, bd=0,
                                    activestyle="none")
        self.det_list.pack(fill="both", expand=True, padx=6, pady=6)

        scrollbar = tk.Scrollbar(frame, orient="vertical",
                                  command=self.det_list.yview,
                                  bg=COLORS["panel"])
        scrollbar.pack(side="right", fill="y")
        self.det_list.config(yscrollcommand=scrollbar.set)

    def _build_settings_panel(self, parent):
        self.settings_win = None  # opened on demand

    # ── Settings Window ───────────────────────────────────────────────────
    def _open_settings(self):
        if self.settings_win and self.settings_win.winfo_exists():
            self.settings_win.lift(); return

        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("380x420")
        win.configure(bg=COLORS["bg"])
        win.resizable(False, False)
        self.settings_win = win

        tk.Label(win, text="⚙  SETTINGS", font=("Courier", 13, "bold"),
                 bg=COLORS["bg"], fg=COLORS["accent"]).pack(pady=(20, 10))

        def section(text):
            tk.Label(win, text=text, font=("Courier", 8),
                     bg=COLORS["bg"], fg=COLORS["muted"]).pack(
                         anchor="w", padx=20, pady=(10, 2))

        # Camera index
        section("CAMERA INDEX")
        cam_var = tk.IntVar(value=self.camera_index)
        tk.Spinbox(win, from_=0, to=4, textvariable=cam_var, width=6,
                   bg=COLORS["panel"], fg=COLORS["text"], relief="flat",
                   font=("Courier", 11), insertbackground=COLORS["accent"],
                   buttonbackground=COLORS["btn_bg"]).pack(anchor="w", padx=20)

        # Model selection
        section("DETECTION MODEL")
        model_var = tk.StringVar(value=self.model_name)
        for name in MODEL_OPTIONS:
            tk.Radiobutton(win, text=name, variable=model_var, value=name,
                           bg=COLORS["bg"], fg=COLORS["text"],
                           selectcolor=COLORS["panel"],
                           font=("Courier", 9),
                           activebackground=COLORS["bg"],
                           activeforeground=COLORS["accent"]).pack(
                               anchor="w", padx=28)

        # Confidence threshold
        section(f"CONFIDENCE THRESHOLD  ({int(self.confidence_thresh*100)}%)")
        conf_var = tk.DoubleVar(value=self.confidence_thresh)
        conf_lbl_ref = [None]

        def on_conf(v):
            v = float(v)
            conf_lbl_ref[0].config(text=f"{int(v*100)}%")

        sl = tk.Scale(win, from_=0.1, to=0.95, resolution=0.05,
                      orient="horizontal", variable=conf_var, command=on_conf,
                      bg=COLORS["bg"], fg=COLORS["text"], troughcolor=COLORS["panel"],
                      highlightthickness=0, font=("Courier", 8),
                      activebackground=COLORS["accent"])
        sl.pack(fill="x", padx=20)
        conf_lbl = tk.Label(win, text=f"{int(self.confidence_thresh*100)}%",
                             font=("Courier", 9), bg=COLORS["bg"],
                             fg=COLORS["accent"])
        conf_lbl.pack()
        conf_lbl_ref[0] = conf_lbl

        def apply():
            self.camera_index = cam_var.get()
            self.confidence_thresh = conf_var.get()
            new_model = model_var.get()
            if new_model != self.model_name:
                self.model_name = new_model
                self._load_model_async()
            messagebox.showinfo("Settings", "Settings applied!\nRestart detection to apply camera changes.")
            win.destroy()

        tk.Button(win, text="✓  APPLY", command=apply,
                  bg=COLORS["accent"], fg=COLORS["bg"],
                  font=("Courier", 10, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(fill="x", padx=20, pady=16, ipady=8)

    # ── Model Loading ─────────────────────────────────────────────────────
    def _load_model_async(self):
        self._set_status("LOADING MODEL…", COLORS["warn"])
        t = threading.Thread(target=self._load_model, daemon=True)
        t.start()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            self.root.after(0, lambda: self._set_status("YOLO NOT INSTALLED", COLORS["danger"]))
            return
        try:
            model_file = MODEL_OPTIONS[self.model_name]
            self.model = YOLO(model_file)
            if TORCH_AVAILABLE and DEVICE == "cuda":
                self.model.to(DEVICE)
            self.root.after(0, lambda: self._set_status("READY", COLORS["success"]))
        except Exception as e:
            self.root.after(0, lambda: self._set_status(f"MODEL ERROR", COLORS["danger"]))
            print(f"Model load error: {e}")

    # ── Detection Thread ─────────────────────────────────────────────────
    def _start(self):
        if self.running:
            return
        if not YOLO_AVAILABLE:
            messagebox.showerror("Error",
                "ultralytics not installed.\n\nRun:\n  pip install ultralytics")
            return
        if self.model is None:
            messagebox.showwarning("Wait", "Model is still loading. Please wait.")
            return
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error",
                f"Cannot open camera index {self.camera_index}.\nCheck camera connection.")
            return
        # Optimize for gaming laptops
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.running = True
        self._set_status("DETECTING", COLORS["success"])
        self.detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.detect_thread.start()
        self._update_canvas()

    def _stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._set_status("STOPPED", COLORS["warn"])
        self._draw_idle_screen()
        self.det_list.delete(0, tk.END)
        self.det_count_lbl.config(text="Objects: 0")
        self.fps_lbl.config(text="FPS: —")

    def _detect_loop(self):
        prev_time = time.time()
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Run inference
            try:
                results = self.model(frame, conf=self.confidence_thresh,
                                      verbose=False, device=DEVICE)
                
                # Manually draw boxes with custom labels
                annotated = frame.copy()
                labels_found = []
                
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = self.model.names[cls_id]
                    # Apply custom label
                    label = self.custom_labels.get(str(cls_id), label)
                    labels_found.append((label, conf))
                    log_detection(self.username, label, conf)
                    
                    # Draw box manually with custom label
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    text = f"{label} {conf:.2f}"
                    cv2.putText(annotated, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                0.6, (0, 255, 0), 2)

                with self.frame_lock:
                    self.current_frame = annotated
                    self.last_labels = labels_found
                    self.detection_count = len(labels_found)
            except Exception as e:
                print(f"Detection error: {e}")
                time.sleep(0.05)
                continue

            # FPS
            now = time.time()
            self.fps = round(1.0 / max(now - prev_time, 1e-5), 1)
            prev_time = now

    def _update_canvas(self):
        if not self.running:
            return
        with self.frame_lock:
            frame = self.current_frame
            labels = self.last_labels[:]
            fps = self.fps
            count = self.detection_count

        if frame is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img = img.resize((self._canvas_w, self._canvas_h), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor="nw", image=photo)
                self.canvas._photo = photo  # prevent GC
            except Exception:
                pass

        # Update labels list
        self.det_list.delete(0, tk.END)
        for label, conf in labels:
            self.det_list.insert(tk.END, f"  {label:<20} {conf:.0%}")
        self.det_count_lbl.config(text=f"Objects: {count}")
        self.fps_lbl.config(text=f"FPS: {fps}")

        if self.running:
            self.root.after(33, self._update_canvas)  # ~30fps UI

    # ── Learn New Object ─────────────────────────────────────────────────
    def _learn_object(self):
        if not self.running:
            messagebox.showinfo("Learn Object",
                "Start detection first, then press Learn\nto name the currently detected objects.")
            return

        with self.frame_lock:
            labels = self.last_labels[:]

        if not labels:
            messagebox.showinfo("Learn Object", "No objects currently detected.\nPoint camera at an object first.")
            return

        # Show detected class IDs and let user rename
        if not YOLO_AVAILABLE or self.model is None:
            return

        win = tk.Toplevel(self.root)
        win.title("Learn New Object")
        win.geometry("360x300")
        win.configure(bg=COLORS["bg"])
        win.resizable(False, False)

        tk.Label(win, text="✚  TEACH NEW LABEL",
                 font=("Courier", 11, "bold"),
                 bg=COLORS["bg"], fg=COLORS["accent"]).pack(pady=(16, 4))
        tk.Label(win, text="Override a detected class with a custom name",
                 font=("Courier", 8), bg=COLORS["bg"],
                 fg=COLORS["muted"]).pack(pady=(0, 12))

        # List detected
        for label, conf in labels[:5]:
            row = tk.Frame(win, bg=COLORS["panel"])
            row.pack(fill="x", padx=16, pady=3)
            orig_label = label

            tk.Label(row, text=label, font=("Courier", 9, "bold"),
                     bg=COLORS["panel"], fg=COLORS["text"],
                     width=16, anchor="w").pack(side="left", padx=8, pady=6)

            entry = tk.Entry(row, bg=COLORS["bg"], fg=COLORS["accent"],
                             font=("Courier", 9), relief="flat",
                             insertbackground=COLORS["accent"])
            entry.insert(0, "new name…")
            entry.pack(side="left", fill="x", expand=True, padx=(0, 4))

            def save_label(e=entry, ol=orig_label):
                new_name = e.get().strip()
                if new_name and new_name != "new name…":
                    # Find class id
                    for cid, name in self.model.names.items():
                        if name == ol or self.custom_labels.get(str(cid)) == ol:
                            self.custom_labels[str(cid)] = new_name
                    save_custom_labels(self.custom_labels)
                    messagebox.showinfo("Learned!", f"'{ol}' → '{new_name}' saved!")
                    win.destroy()

            tk.Button(row, text="SAVE", command=save_label,
                      bg=COLORS["accent2"], fg="white",
                      font=("Courier", 8, "bold"), relief="flat",
                      cursor="hand2").pack(side="right", padx=4, pady=4,
                                           ipady=2, ipadx=4)

    # ── Helpers ───────────────────────────────────────────────────────────
    def _draw_idle_screen(self):
        self.canvas.delete("all")
        w = self._canvas_w; h = self._canvas_h
        self.canvas.create_rectangle(0, 0, w, h, fill="#080a0f", outline="")
        self.canvas.create_text(w//2, h//2 - 20, text="⬡",
                                 font=("Courier", 40), fill=COLORS["border"])
        self.canvas.create_text(w//2, h//2 + 30,
                                 text="Press  ▶ START  to begin detection",
                                 font=("Courier", 11), fill=COLORS["muted"])

        if not YOLO_AVAILABLE:
            self.canvas.create_text(w//2, h//2 + 70,
                                     text="⚠  Install:  pip install ultralytics",
                                     font=("Courier", 10), fill=COLORS["warn"])

    def _on_canvas_resize(self, event):
        self._canvas_w = event.width
        self._canvas_h = event.height
        if not self.running:
            self._draw_idle_screen()

    def _set_status(self, text, color):
        self.status_dot.config(fg=color)
        self.status_lbl.config(text=text, fg=color)

    def _exit(self):
        if messagebox.askyesno("Exit", "Exit ObjectAI?"):
            self._stop()
            self.root.destroy()


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def main():
    init_db()
    
    # Launch login window
    login_window = LoginWindow()
    username = login_window.run()
    
    if username:
        print(f"✅ Authenticated: {username}")
        DetectionApp(username)
    else:
        print("❌ Authentication cancelled. Exiting.")


if __name__ == "__main__":
    main()



# ═══════════════════════════════════════════════════════════════════════════
#  MAIN DETECTION APP
# ═══════════════════════════════════════════════════════════════════════════
class DetectionApp:
    def __init__(self, username):
        self.username = username
        self.running = False
        self.cap = None
        self.model = None
        self.model_name = "YOLOv8n (Fast)"
        self.custom_labels = load_custom_labels()
        self.confidence_thresh = 0.45
        self.camera_index = 0
        self.detect_thread = None
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.fps = 0
        self.detection_count = 0
        self.last_labels = []
        self.paused = False

        self.root = tk.Tk()
        self.root.title(f"ObjectAI  —  {username}")
        self.root.geometry("1140x720")
        self.root.configure(bg=COLORS["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._exit)
        self._center()
        self._build_ui()
        self._load_model_async()
        self.root.mainloop()

    def _center(self):
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"+{(sw-1140)//2}+{(sh-720)//2}")

    # ── UI Construction ───────────────────────────────────────────────────
    def _build_ui(self):
        # Top bar
        topbar = tk.Frame(self.root, bg=COLORS["panel"], height=48)
        topbar.pack(fill="x")
        topbar.pack_propagate(False)
        tk.Label(topbar, text="⬡ ObjectAI", font=("Courier", 13, "bold"),
                 bg=COLORS["panel"], fg=COLORS["accent"]).pack(side="left", padx=16)
        tk.Label(topbar, text=f"USER: {self.username.upper()}",
                 font=("Courier", 8), bg=COLORS["panel"],
                 fg=COLORS["muted"]).pack(side="left", padx=4)

        # Status indicator
        self.status_dot = tk.Label(topbar, text="●", font=("Courier", 14),
                                    bg=COLORS["panel"], fg=COLORS["muted"])
        self.status_dot.pack(side="right", padx=6)
        self.status_lbl = tk.Label(topbar, text="IDLE", font=("Courier", 8, "bold"),
                                    bg=COLORS["panel"], fg=COLORS["muted"])
        self.status_lbl.pack(side="right")

        # Main layout
        main = tk.Frame(self.root, bg=COLORS["bg"])
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # Left: camera feed
        left = tk.Frame(main, bg=COLORS["bg"])
        left.pack(side="left", fill="both", expand=True)

        cam_header = tk.Frame(left, bg=COLORS["bg"])
        cam_header.pack(fill="x", pady=(0, 4))
        tk.Label(cam_header, text="CAMERA FEED", font=("Courier", 8, "bold"),
                 bg=COLORS["bg"], fg=COLORS["muted"]).pack(side="left")
        self.fps_lbl = tk.Label(cam_header, text="FPS: —",
                                 font=("Courier", 8), bg=COLORS["bg"],
                                 fg=COLORS["accent"])
        self.fps_lbl.pack(side="right")

        self.canvas = tk.Canvas(left, bg="#080a0f", highlightthickness=1,
                                 highlightbackground=COLORS["border"])
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._canvas_w = 780
        self._canvas_h = 560
        self._draw_idle_screen()

        # Right panel
        right = tk.Frame(main, bg=COLORS["bg"], width=300)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        self._build_controls(right)
        self._build_detections_panel(right)
        self._build_settings_panel(right)

    def _build_controls(self, parent):
        frame = tk.LabelFrame(parent, text=" CONTROLS ", font=("Courier", 8),
                               bg=COLORS["bg"], fg=COLORS["muted"],
                               bd=1, relief="flat",
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        frame.pack(fill="x", pady=(0, 8))

        btn_data = [
            ("▶  START", self._start, COLORS["success"]),
            ("■  STOP",  self._stop,  COLORS["warn"]),
        ]
        for txt, cmd, col in btn_data:
            b = tk.Button(frame, text=txt, command=cmd, bg=col,
                          fg=COLORS["bg"], font=("Courier", 10, "bold"),
                          relief="flat", bd=0, cursor="hand2",
                          activebackground=COLORS["accent2"],
                          activeforeground="white")
            b.pack(fill="x", padx=8, pady=3, ipady=7)

        row = tk.Frame(frame, bg=COLORS["bg"])
        row.pack(fill="x", padx=8, pady=3)
        tk.Button(row, text="⚙ SETTINGS", command=self._open_settings,
                  bg=COLORS["btn_bg"], fg=COLORS["text"],
                  font=("Courier", 9, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(side="left", fill="x", expand=True,
                                       ipady=6, padx=(0, 3))
        tk.Button(row, text="✚ LEARN", command=self._learn_object,
                  bg=COLORS["accent2"], fg="white",
                  font=("Courier", 9, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(side="right", fill="x", expand=True,
                                       ipady=6)

        tk.Button(frame, text="✕  EXIT", command=self._exit,
                  bg=COLORS["danger"], fg="white",
                  font=("Courier", 10, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(fill="x", padx=8, pady=(3, 8), ipady=7)

    def _build_detections_panel(self, parent):
        frame = tk.LabelFrame(parent, text=" LIVE DETECTIONS ",
                               font=("Courier", 8), bg=COLORS["bg"],
                               fg=COLORS["muted"], bd=1, relief="flat",
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        frame.pack(fill="both", expand=True, pady=(0, 8))

        self.det_count_lbl = tk.Label(frame, text="Objects: 0",
                                       font=("Courier", 9, "bold"),
                                       bg=COLORS["bg"], fg=COLORS["accent"])
        self.det_count_lbl.pack(anchor="w", padx=8, pady=(4, 0))

        self.det_list = tk.Listbox(frame, bg=COLORS["panel"], fg=COLORS["text"],
                                    font=("Courier", 9), relief="flat",
                                    selectbackground=COLORS["accent2"],
                                    highlightthickness=0, bd=0,
                                    activestyle="none")
        self.det_list.pack(fill="both", expand=True, padx=6, pady=6)

        scrollbar = tk.Scrollbar(frame, orient="vertical",
                                  command=self.det_list.yview,
                                  bg=COLORS["panel"])
        scrollbar.pack(side="right", fill="y")
        self.det_list.config(yscrollcommand=scrollbar.set)

    def _build_settings_panel(self, parent):
        self.settings_win = None  # opened on demand

    # ── Settings Window ───────────────────────────────────────────────────
    def _open_settings(self):
        if self.settings_win and self.settings_win.winfo_exists():
            self.settings_win.lift(); return

        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("380x420")
        win.configure(bg=COLORS["bg"])
        win.resizable(False, False)
        self.settings_win = win

        tk.Label(win, text="⚙  SETTINGS", font=("Courier", 13, "bold"),
                 bg=COLORS["bg"], fg=COLORS["accent"]).pack(pady=(20, 10))

        def section(text):
            tk.Label(win, text=text, font=("Courier", 8),
                     bg=COLORS["bg"], fg=COLORS["muted"]).pack(
                         anchor="w", padx=20, pady=(10, 2))

        # Camera index
        section("CAMERA INDEX")
        cam_var = tk.IntVar(value=self.camera_index)
        tk.Spinbox(win, from_=0, to=4, textvariable=cam_var, width=6,
                   bg=COLORS["panel"], fg=COLORS["text"], relief="flat",
                   font=("Courier", 11), insertbackground=COLORS["accent"],
                   buttonbackground=COLORS["btn_bg"]).pack(anchor="w", padx=20)

        # Model selection
        section("DETECTION MODEL")
        model_var = tk.StringVar(value=self.model_name)
        for name in MODEL_OPTIONS:
            tk.Radiobutton(win, text=name, variable=model_var, value=name,
                           bg=COLORS["bg"], fg=COLORS["text"],
                           selectcolor=COLORS["panel"],
                           font=("Courier", 9),
                           activebackground=COLORS["bg"],
                           activeforeground=COLORS["accent"]).pack(
                               anchor="w", padx=28)

        # Confidence threshold
        section(f"CONFIDENCE THRESHOLD  ({int(self.confidence_thresh*100)}%)")
        conf_var = tk.DoubleVar(value=self.confidence_thresh)
        conf_lbl_ref = [None]

        def on_conf(v):
            v = float(v)
            conf_lbl_ref[0].config(text=f"{int(v*100)}%")

        sl = tk.Scale(win, from_=0.1, to=0.95, resolution=0.05,
                      orient="horizontal", variable=conf_var, command=on_conf,
                      bg=COLORS["bg"], fg=COLORS["text"], troughcolor=COLORS["panel"],
                      highlightthickness=0, font=("Courier", 8),
                      activebackground=COLORS["accent"])
        sl.pack(fill="x", padx=20)
        conf_lbl = tk.Label(win, text=f"{int(self.confidence_thresh*100)}%",
                             font=("Courier", 9), bg=COLORS["bg"],
                             fg=COLORS["accent"])
        conf_lbl.pack()
        conf_lbl_ref[0] = conf_lbl

        def apply():
            self.camera_index = cam_var.get()
            self.confidence_thresh = conf_var.get()
            new_model = model_var.get()
            if new_model != self.model_name:
                self.model_name = new_model
                self._load_model_async()
            messagebox.showinfo("Settings", "Settings applied!\nRestart detection to apply camera changes.")
            win.destroy()

        tk.Button(win, text="✓  APPLY", command=apply,
                  bg=COLORS["accent"], fg=COLORS["bg"],
                  font=("Courier", 10, "bold"), relief="flat", bd=0,
                  cursor="hand2").pack(fill="x", padx=20, pady=16, ipady=8)

    # ── Model Loading ─────────────────────────────────────────────────────
    def _load_model_async(self):
        self._set_status("LOADING MODEL…", COLORS["warn"])
        t = threading.Thread(target=self._load_model, daemon=True)
        t.start()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            self.root.after(0, lambda: self._set_status("YOLO NOT INSTALLED", COLORS["danger"]))
            return
        try:
            model_file = MODEL_OPTIONS[self.model_name]
            self.model = YOLO(model_file)
            if TORCH_AVAILABLE and DEVICE == "cuda":
                self.model.to(DEVICE)
            self.root.after(0, lambda: self._set_status("READY", COLORS["success"]))
        except Exception as e:
            self.root.after(0, lambda: self._set_status(f"MODEL ERROR", COLORS["danger"]))
            print(f"Model load error: {e}")

    # ── Detection Thread ─────────────────────────────────────────────────
    def _start(self):
        if self.running:
            return
        if not YOLO_AVAILABLE:
            messagebox.showerror("Error",
                "ultralytics not installed.\n\nRun:\n  pip install ultralytics")
            return
        if self.model is None:
            messagebox.showwarning("Wait", "Model is still loading. Please wait.")
            return
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error",
                f"Cannot open camera index {self.camera_index}.\nCheck camera connection.")
            return
        # Optimize for gaming laptops
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.running = True
        self._set_status("DETECTING", COLORS["success"])
        self.detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.detect_thread.start()
        self._update_canvas()

    def _stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._set_status("STOPPED", COLORS["warn"])
        self._draw_idle_screen()
        self.det_list.delete(0, tk.END)
        self.det_count_lbl.config(text="Objects: 0")
        self.fps_lbl.config(text="FPS: —")

    def _detect_loop(self):
        prev_time = time.time()
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Run inference
            try:
                results = self.model(frame, conf=self.confidence_thresh,
                                      verbose=False, device=DEVICE)
                
                # Manually draw boxes with custom labels
                annotated = frame.copy()
                labels_found = []
                
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = self.model.names[cls_id]
                    # Apply custom label
                    label = self.custom_labels.get(str(cls_id), label)
                    labels_found.append((label, conf))
                    log_detection(self.username, label, conf)
                    
                    # Draw box manually with custom label
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    text = f"{label} {conf:.2f}"
                    cv2.putText(annotated, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                0.6, (0, 255, 0), 2)

                with self.frame_lock:
                    self.current_frame = annotated
                    self.last_labels = labels_found
                    self.detection_count = len(labels_found)
            except Exception as e:
                print(f"Detection error: {e}")
                time.sleep(0.05)
                continue

            # FPS
            now = time.time()
            self.fps = round(1.0 / max(now - prev_time, 1e-5), 1)
            prev_time = now

    def _update_canvas(self):
        if not self.running:
            return
        with self.frame_lock:
            frame = self.current_frame
            labels = self.last_labels[:]
            fps = self.fps
            count = self.detection_count

        if frame is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img = img.resize((self._canvas_w, self._canvas_h), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor="nw", image=photo)
                self.canvas._photo = photo  # prevent GC
            except Exception:
                pass

        # Update labels list
        self.det_list.delete(0, tk.END)
        for label, conf in labels:
            self.det_list.insert(tk.END, f"  {label:<20} {conf:.0%}")
        self.det_count_lbl.config(text=f"Objects: {count}")
        self.fps_lbl.config(text=f"FPS: {fps}")

        if self.running:
            self.root.after(33, self._update_canvas)  # ~30fps UI

    # ── Learn New Object ─────────────────────────────────────────────────
    def _learn_object(self):
        if not self.running:
            messagebox.showinfo("Learn Object",
                "Start detection first, then press Learn\nto name the currently detected objects.")
            return

        with self.frame_lock:
            labels = self.last_labels[:]

        if not labels:
            messagebox.showinfo("Learn Object", "No objects currently detected.\nPoint camera at an object first.")
            return

        # Show detected class IDs and let user rename
        if not YOLO_AVAILABLE or self.model is None:
            return

        win = tk.Toplevel(self.root)
        win.title("Learn New Object")
        win.geometry("360x300")
        win.configure(bg=COLORS["bg"])
        win.resizable(False, False)

        tk.Label(win, text="✚  TEACH NEW LABEL",
                 font=("Courier", 11, "bold"),
                 bg=COLORS["bg"], fg=COLORS["accent"]).pack(pady=(16, 4))
        tk.Label(win, text="Override a detected class with a custom name",
                 font=("Courier", 8), bg=COLORS["bg"],
                 fg=COLORS["muted"]).pack(pady=(0, 12))

        # List detected
        for label, conf in labels[:5]:
            row = tk.Frame(win, bg=COLORS["panel"])
            row.pack(fill="x", padx=16, pady=3)
            orig_label = label

            tk.Label(row, text=label, font=("Courier", 9, "bold"),
                     bg=COLORS["panel"], fg=COLORS["text"],
                     width=16, anchor="w").pack(side="left", padx=8, pady=6)

            entry = tk.Entry(row, bg=COLORS["bg"], fg=COLORS["accent"],
                             font=("Courier", 9), relief="flat",
                             insertbackground=COLORS["accent"])
            entry.insert(0, "new name…")
            entry.pack(side="left", fill="x", expand=True, padx=(0, 4))

            def save_label(e=entry, ol=orig_label):
                new_name = e.get().strip()
                if new_name and new_name != "new name…":
                    # Find class id
                    for cid, name in self.model.names.items():
                        if name == ol or self.custom_labels.get(str(cid)) == ol:
                            self.custom_labels[str(cid)] = new_name
                    save_custom_labels(self.custom_labels)
                    messagebox.showinfo("Learned!", f"'{ol}' → '{new_name}' saved!")
                    win.destroy()

            tk.Button(row, text="SAVE", command=save_label,
                      bg=COLORS["accent2"], fg="white",
                      font=("Courier", 8, "bold"), relief="flat",
                      cursor="hand2").pack(side="right", padx=4, pady=4,
                                           ipady=2, ipadx=4)

    # ── Helpers ───────────────────────────────────────────────────────────
    def _draw_idle_screen(self):
        self.canvas.delete("all")
        w = self._canvas_w; h = self._canvas_h
        self.canvas.create_rectangle(0, 0, w, h, fill="#080a0f", outline="")
        self.canvas.create_text(w//2, h//2 - 20, text="⬡",
                                 font=("Courier", 40), fill=COLORS["border"])
        self.canvas.create_text(w//2, h//2 + 30,
                                 text="Press  ▶ START  to begin detection",
                                 font=("Courier", 11), fill=COLORS["muted"])

        if not YOLO_AVAILABLE:
            self.canvas.create_text(w//2, h//2 + 70,
                                     text="⚠  Install:  pip install ultralytics",
                                     font=("Courier", 10), fill=COLORS["warn"])

    def _on_canvas_resize(self, event):
        self._canvas_w = event.width
        self._canvas_h = event.height
        if not self.running:
            self._draw_idle_screen()

    def _set_status(self, text, color):
        self.status_dot.config(fg=color)
        self.status_lbl.config(text=text, fg=color)

    def _exit(self):
        if messagebox.askyesno("Exit", "Exit ObjectAI?"):
            self._stop()
            self.root.destroy()


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def main():
    init_db()
    
    # Launch login window
    login_window = LoginWindow()
    username = login_window.run()
    
    if username:
        print(f"✅ Authenticated: {username}")
        DetectionApp(username)
    else:
        print("❌ Authentication cancelled. Exiting.")


if __name__ == "__main__":
    main()
