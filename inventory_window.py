import queue
import sqlite3
import threading
import time
import types
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import messagebox, ttk

from barcode_scanner import DECODE_INTERVAL_SECONDS, BarcodeScanGate, decode_linear_barcode
from gesture_controls import GestureDebouncer, classify_gesture
from inventory_database import InventoryDatabase


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class BarcodeInventoryApp:
    def __init__(self, root, database_path, camera_index=0):
        self.root = root
        self.root.title("Evidencia tovaru podľa čiarových kódov")
        self.root.geometry("1400x820")
        self.root.minsize(1100, 720)
        self.database = InventoryDatabase(database_path)
        self.camera_index = camera_index

        self.camera = None
        self.landmarker = None
        self.camera_thread = None
        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.pending_actions = queue.Queue()
        self.last_barcode = ""
        self.mode = "scan"
        self.scanning_enabled = True
        self.gesture_debouncer = GestureDebouncer()
        self.scan_gate = BarcodeScanGate()
        self.last_decode_time = 0.0

        self._build_ui()
        self._refresh_products()
        self._start_camera()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(30, self._show_frame)

    def _build_ui(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        self.root.configure(background="#f3f5f8")
        style.configure("TFrame", background="#f3f5f8")
        style.configure("TLabel", background="#ffffff", foreground="#243247")
        style.configure(
            "Section.TLabelframe",
            background="#ffffff",
            bordercolor="#dce3ed",
            relief="solid",
            padding=12,
        )
        style.configure(
            "Section.TLabelframe.Label",
            background="#ffffff",
            foreground="#172b4d",
            font=("Segoe UI", 12, "bold"),
        )
        style.configure(
            "Primary.TButton",
            background="#1769aa",
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(10, 7),
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#12578f"), ("pressed", "#0d4778")],
        )
        style.configure(
            "Treeview",
            background="#ffffff",
            fieldbackground="#ffffff",
            rowheight=30,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Treeview.Heading",
            background="#e8eef5",
            foreground="#243247",
            font=("Segoe UI", 10, "bold"),
            padding=(6, 8),
        )
        style.map(
            "Treeview",
            background=[("selected", "#cfe5f7")],
            foreground=[("selected", "#172b4d")],
        )

        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(
            self.root, text="Kamera a ovládanie", style="Section.TLabelframe"
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=12)
        right = ttk.LabelFrame(
            self.root, text="Tovar", style="Section.TLabelframe"
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)

        self.video_label = ttk.Label(left, text="Pripájam sa ku kamere...")
        self.video_label.pack(fill="both", expand=True)
        self.status_var = tk.StringVar(value="Skenovanie je zapnuté")
        ttk.Label(left, textvariable=self.status_var).pack(anchor="w", pady=(8, 0))
        self.mode_button = ttk.Button(
            left,
            text="Zapnúť ovládanie gestami",
            command=self._toggle_mode,
        )
        self.mode_button.pack(anchor="w", pady=(6, 0))
        ttk.Label(
            left,
            text=(
                "V režime gest: ľavý palec hore +5, pravý palec hore -5; "
                "ľavý ukazovák hore +1, pravý ukazovák hore -1; "
                "režim zmeníte tlačidlom. Najprv vyberte tovar v tabuľke."
            ),
            wraplength=520,
        ).pack(anchor="w", pady=(4, 0))

        ttk.Label(right, text="Čiarový kód").grid(row=1, column=0, sticky="w")
        self.barcode_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.barcode_var).grid(
            row=1, column=1, sticky="ew", padx=(8, 0)
        )
        ttk.Label(right, text="Názov tovaru").grid(row=2, column=0, sticky="w", pady=6)
        self.name_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.name_var).grid(
            row=2, column=1, sticky="ew", padx=(8, 0), pady=6
        )
        self.add_button = ttk.Button(
            right,
            text="Pridať tovar do databázy",
            command=self._add_product,
            style="Primary.TButton",
        )
        self.add_button.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 12))

        quantity_controls = ttk.Frame(right)
        quantity_controls.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        for column in range(4):
            quantity_controls.columnconfigure(column, weight=1)
        ttk.Button(quantity_controls, text="+1", command=lambda: self._adjust_selected_quantity(1)).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(quantity_controls, text="+5", command=lambda: self._adjust_selected_quantity(5)).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        ttk.Button(quantity_controls, text="-1", command=lambda: self._adjust_selected_quantity(-1)).grid(
            row=0, column=2, sticky="ew", padx=4
        )
        ttk.Button(quantity_controls, text="-5", command=lambda: self._adjust_selected_quantity(-5)).grid(
            row=0, column=3, sticky="ew", padx=(4, 0)
        )

        columns = ("barcode", "name", "quantity")
        self.products = ttk.Treeview(right, columns=columns, show="headings", height=12)
        self.products.heading("barcode", text="Čiarový kód")
        self.products.heading("name", text="Tovar")
        self.products.heading("quantity", text="Množstvo")
        self.products.column("barcode", width=145)
        self.products.column("name", width=145)
        self.products.column("quantity", width=65, anchor="center")
        self.products.grid(row=5, column=0, columnspan=2, sticky="nsew")
        right.rowconfigure(5, weight=1)
        right.columnconfigure(1, weight=1)

    def _start_camera(self):
        self.camera = cv2.VideoCapture(self.camera_index)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            self.status_var.set(
                f"Kameru s indexom {self.camera_index} sa nepodarilo otvoriť"
            )
            return
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

        model_path = Path(__file__).with_name("hand_landmarker.task")
        if not model_path.exists():
            self.status_var.set("Načítava sa model na rozpoznávanie gest...")
            try:
                urlretrieve(MODEL_URL, model_path)
            except Exception as error:
                self.camera.release()
                self.camera = None
                raise RuntimeError(
                    f"Model gest sa nepodarilo stiahnuť: {error}"
                ) from error

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.stop_event.clear()
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()

    def _camera_loop(self):
        camera_mode = None
        while not self.stop_event.is_set() and self.camera is not None:
            success, camera_frame = self.camera.read()
            if not success:
                time.sleep(0.03)
                continue

            mode = self.mode
            if mode != camera_mode:
                self.gesture_debouncer.reset()
                camera_mode = mode

            frame = cv2.flip(camera_frame, 1)
            now = time.monotonic()
            gesture = "UNKNOWN"
            if mode == "gesture":
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self.landmarker.detect_for_video(mp_image, int(now * 1000))

                if result.hand_landmarks:
                    hand_points = result.hand_landmarks[0]
                    # The frame is mirrored above, matching MediaPipe's handedness convention.
                    handedness = (
                        result.handedness[0][0].category_name
                        if result.handedness and result.handedness[0]
                        else "UNKNOWN"
                    )
                    gesture = classify_gesture(
                        types.SimpleNamespace(landmark=hand_points),
                        handedness,
                    )
                    for point in hand_points:
                        cv2.circle(
                            frame,
                            (
                                int(point.x * frame.shape[1]),
                                int(point.y * frame.shape[0]),
                            ),
                            3,
                            (0, 230, 255),
                            -1,
                        )

                action = self.gesture_debouncer.update(gesture)
                if action:
                    self.pending_actions.put(("gesture", action))

            barcode = ""
            if (
                mode == "scan"
                and self.scanning_enabled
                and now - self.last_decode_time >= DECODE_INTERVAL_SECONDS
            ):
                self.last_decode_time = now
                decoded, coordinate_scale = decode_linear_barcode(camera_frame)
                if decoded:
                    barcode = decoded.text.strip()
                    barcode_type = decoded.format.name
                    corners = (
                        decoded.position.top_left,
                        decoded.position.top_right,
                        decoded.position.bottom_right,
                        decoded.position.bottom_left,
                    )
                    outline = np.array(
                        [
                            [
                                frame.shape[1] - 1 - point.x / coordinate_scale,
                                point.y / coordinate_scale,
                            ]
                            for point in corners
                        ],
                        dtype=np.int32,
                    )
                    cv2.polylines(frame, [outline], True, (0, 255, 0), 3)
                    cv2.putText(
                        frame,
                        f"{barcode_type}: {barcode[:32]}",
                        (20, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

            if barcode:
                self.last_barcode = barcode
                if self.scan_gate.should_count(barcode, now):
                    self.pending_actions.put(("scan", barcode))

            mode_label = (
                "GESTURE CONTROL"
                if mode == "gesture"
                else "SCANNING"
                if self.scanning_enabled
                else "SCANNING PAUSED"
            )
            cv2.putText(
                frame,
                mode_label,
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 255) if mode == "gesture" else (255, 255, 255),
                2,
            )

            with self.frame_lock:
                self.latest_frame = (frame, gesture, barcode)

    def _handle_gesture(self, action):
        if self.mode != "gesture":
            return
        if action == "LEFT_INDEX":
            self._adjust_selected_quantity(1)
        elif action == "RIGHT_INDEX":
            self._adjust_selected_quantity(-1)
        elif action == "LEFT_THUMB":
            self._adjust_selected_quantity(5)
        elif action == "RIGHT_THUMB":
            self._adjust_selected_quantity(-5)

    def _handle_scan(self, barcode):
        self.last_barcode = barcode
        self.barcode_var.set(barcode)
        self.status_var.set(
            f"Rozpoznaný kód {barcode}: zadajte názov a pridajte tovar"
        )

    def _get_selected_barcode(self):
        selection = self.products.selection()
        if selection:
            return str(self.products.item(selection[0], "values")[0])
        return ""

    def _adjust_selected_quantity(self, amount):
        barcode = self._get_selected_barcode()
        if not barcode:
            self.status_var.set("Najprv vyberte tovar v tabuľke")
            return
        try:
            result = self.database.adjust_quantity(barcode, amount)
        except sqlite3.Error as error:
            messagebox.showerror("Chyba databázy", str(error))
            return

        if result == "missing":
            self.status_var.set("Vybraný čiarový kód sa v databáze nenachádza")
        elif result == "deleted":
            self.status_var.set("Množstvo kleslo na nulu; tovar bol odstránený")
            self._refresh_products()
        else:
            sign = "+" if amount > 0 else ""
            self.status_var.set(f"Množstvo tovaru {barcode} upravené o {sign}{amount}")
            self._refresh_products()

    def _toggle_mode(self):
        if self.mode == "scan":
            self._set_mode("gesture", scanning_enabled=False)
        else:
            self._set_mode("scan", scanning_enabled=True)

    def _set_mode(self, mode, scanning_enabled):
        self.mode = mode
        self.scanning_enabled = scanning_enabled
        if mode == "gesture":
            self.mode_button.configure(text="Späť na skenovanie")
            self.status_var.set(
                "Režim gest: skenovanie čiarových kódov je pozastavené"
            )
        else:
            self.mode_button.configure(text="Zapnúť ovládanie gestami")
            self.status_var.set(
                "Skenovanie je zapnuté"
                if scanning_enabled
                else "Skenovanie je pozastavené"
            )

    def _show_frame(self):
        while True:
            try:
                action_type, action = self.pending_actions.get_nowait()
            except queue.Empty:
                break
            if action_type == "gesture":
                self._handle_gesture(action)
            elif action_type == "scan":
                self._handle_scan(action)

        with self.frame_lock:
            current = self.latest_frame

        if current:
            frame, gesture, barcode = current
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            image.thumbnail((720, 560))
            photo = ImageTk.PhotoImage(image=image)
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo
            if barcode and barcode != self.barcode_var.get():
                self.barcode_var.set(barcode)
                self.status_var.set(
                    f"Rozpoznaný kód {barcode}; zadajte názov a kliknite na „Pridať“"
                )
        elif self.camera is None:
            self.video_label.configure(text="Kamera nie je dostupná")

        self.root.after(30, self._show_frame)

    def _add_product(self):
        barcode = self.barcode_var.get().strip()
        if not barcode:
            self.status_var.set("Najprv naskenujte čiarový kód")
            return
        try:
            self.database.add_product(barcode, self.name_var.get())
        except (sqlite3.Error, ValueError) as error:
            messagebox.showerror("Chyba databázy", str(error))
            return
        self.status_var.set(f"Tovar uložený: {barcode}")
        self._refresh_products()
        self.barcode_var.set("")
        self.name_var.set("")

    def _refresh_products(self):
        selected_barcode = self._get_selected_barcode()
        for item in self.products.get_children():
            self.products.delete(item)
        for barcode, name, quantity, _updated_at in self.database.list_products():
            item = self.products.insert(
                "", "end", values=(barcode, name or "—", quantity)
            )
            if barcode == selected_barcode:
                self.products.selection_set(item)
                self.products.focus(item)

    def close(self):
        self.stop_event.set()
        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=2)
        if self.landmarker:
            self.landmarker.close()
        if self.camera:
            self.camera.release()
        self.root.destroy()
