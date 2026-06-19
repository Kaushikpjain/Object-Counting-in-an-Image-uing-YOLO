import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import time
from threading import Thread
import numpy as np


class AICounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Object Counter")
        self.root.geometry("1000x700")
        self.root.configure(bg="#f0f2f5")

        # Variables
        self.cap = None
        self.running = False
        self.detection_color = (0, 255, 0)  # Green boxes for detected objects
        self.confidence_threshold = 0.5
        self.selected_model = "YOLOv3"  # Default model

        # Load AI models
        self.load_ai_models()

        # GUI Setup
        self.setup_ui()

    def load_ai_models(self):
        """Initialize different AI models for object detection"""
        # YOLOv3
        self.yolo_net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
        with open("coco.names", "r") as f:
            self.yolo_classes = [line.strip() for line in f.readlines()]
        self.yolo_layer_names = self.yolo_net.getLayerNames()
        self.yolo_output_layers = [self.yolo_layer_names[i[0] - 1] for i in self.yolo_net.getUnconnectedOutLayers()]

        # Haar Cascade (for face detection example)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # MobileNet SSD (another option)
        self.ssd_net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")
        self.ssd_classes = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
                            "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
                            "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

    def setup_ui(self):
        # Header
        header_frame = tk.Frame(self.root, bg="#2c3e50")
        header_frame.pack(fill="x", padx=10, pady=10)

        self.header = tk.Label(
            header_frame,
            text="AI Object Counter",
            font=("Arial", 24, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        self.header.pack(pady=15)

        # Main Content
        main_frame = tk.Frame(self.root, bg="#f0f2f5")
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Left Panel (Controls)
        control_frame = tk.Frame(main_frame, bg="#ecf0f1", bd=2, relief="groove")
        control_frame.pack(side="left", fill="y", padx=(0, 10), pady=10)

        # Model Selection
        model_label = tk.Label(
            control_frame,
            text="AI Model:",
            font=("Arial", 12, "bold"),
            bg="#ecf0f1",
            fg="black"
        )
        model_label.pack(pady=(10, 5))

        self.model_var = tk.StringVar(value=self.selected_model)
        models = ["YOLOv3", "MobileNet SSD", "Haar Cascade (Faces)"]

        for model in models:
            rb = tk.Radiobutton(
                control_frame,
                text=model,
                variable=self.model_var,
                value=model,
                command=self.change_model,
                bg="#ecf0f1",
                font=("Arial", 10)
            )
            rb.pack(anchor="w", padx=20)

        # Confidence Threshold
        self.confidence_slider = self.create_slider(
            control_frame,
            "Confidence Threshold:",
            0, 100, int(self.confidence_threshold * 100),
            self.update_confidence,
            from_=10, to=90
        )

        # Buttons
        button_frame = tk.Frame(control_frame, bg="#ecf0f1")
        button_frame.pack(pady=20)

        self.btn_upload = ttk.Button(
            button_frame,
            text="Upload Image",
            command=self.upload_image,
            style="Accent.TButton"
        )
        self.btn_upload.pack(fill="x", pady=5)

        self.btn_webcam = ttk.Button(
            button_frame,
            text="Start Webcam",
            command=self.toggle_webcam,
            style="Accent.TButton"
        )
        self.btn_webcam.pack(fill="x", pady=5)

        self.btn_save = ttk.Button(
            button_frame,
            text="Save Result",
            command=self.save_result,
            state="disabled"
        )
        self.btn_save.pack(fill="x", pady=5)

        # Right Panel (Display)
        display_frame = tk.Frame(main_frame, bg="#bdc3c7")
        display_frame.pack(side="right", fill="both", expand=True, pady=10)

        self.canvas = tk.Canvas(display_frame, bg="black")
        self.canvas.pack(fill="both", expand=True)

        # Results
        result_frame = tk.Frame(self.root, bg="#f0f2f5")
        result_frame.pack(fill="x", padx=20, pady=(0, 10))

        self.count_label = tk.Label(
            result_frame,
            text="Objects Detected: 0",
            font=("Arial", 14, "bold"),
            bg="#f0f2f5",
            fg="black"
        )
        self.count_label.pack(side="left")

        self.fps_label = tk.Label(
            result_frame,
            text="FPS: -",
            font=("Arial", 12),
            bg="#f0f2f5",
            fg="black"
        )
        self.fps_label.pack(side="right")

        # Configure styles
        self.style = ttk.Style()
        self.style.configure("Accent.TButton", font=("Arial", 12), padding=10)

    def create_slider(self, parent, label_text, from_, to, initial, command, **kwargs):
        frame = tk.Frame(parent, bg="#ecf0f1")
        frame.pack(fill="x", padx=10, pady=5)

        tk.Label(
            frame,
            text=label_text,
            font=("Arial", 10),
            bg="#ecf0f1",
            fg="black"
        ).pack(anchor="w")

        slider = ttk.Scale(
            frame,
            from_=from_,
            to=to,
            value=initial,
            command=lambda v: command(int(float(v))),
            orient="horizontal"
        )
        slider.pack(fill="x")

        value_label = tk.Label(
            frame,
            text=str(initial / 100 if kwargs.get('percentage', False) else initial),
            font=("Arial", 10),
            bg="#ecf0f1",
            fg="black",
            width=5
        )
        value_label.pack(side="right")

        return slider, value_label

    def change_model(self):
        self.selected_model = self.model_var.get()
        messagebox.showinfo("Model Changed", f"Using {self.selected_model} for detection")

    def update_confidence(self, value):
        self.confidence_threshold = value / 100
        self.confidence_slider[1].config(text=f"{value / 100:.2f}")

    def detect_objects_ai(self, frame):
        start_time = time.time()
        height, width = frame.shape[:2]
        count = 0
        boxes = []

        if self.selected_model == "YOLOv3":
            # YOLOv3 detection
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            self.yolo_net.setInput(blob)
            outs = self.yolo_net.forward(self.yolo_output_layers)

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]

                    if confidence > self.confidence_threshold:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)

                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        boxes.append([x, y, w, h])
                        count += 1

        elif self.selected_model == "MobileNet SSD":
            # MobileNet SSD detection
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
            self.ssd_net.setInput(blob)
            detections = self.ssd_net.forward()

            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]

                if confidence > self.confidence_threshold:
                    box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
                    (x, y, x2, y2) = box.astype("int")
                    w = x2 - x
                    h = y2 - y

                    boxes.append([x, y, w, h])
                    count += 1

        elif self.selected_model == "Haar Cascade (Faces)":
            # Haar Cascade face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                boxes.append([x, y, w, h])
                count += 1

        # Calculate FPS
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0

        return count, boxes, fps

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None:
            messagebox.showerror("Error", "Could not load image.")
            return

        frame = cv2.resize(frame, (640, 480))
        count, boxes, fps = self.detect_objects_ai(frame)

        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), self.detection_color, 2)
            cv2.putText(frame, f"{self.selected_model}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.detection_color, 2)

        # Update display
        self.update_display(frame)
        self.count_label.config(text=f"Objects Detected: {count}")
        self.fps_label.config(text=f"FPS: {fps:.1f}")
        self.btn_save.config(state="normal")
        self.last_result = frame

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.process_image(file_path)

    def toggle_webcam(self):
        if not self.running:
            self.start_webcam()
        else:
            self.stop_webcam()

    def start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not access webcam.")
            return

        self.running = True
        self.btn_webcam.config(text="Stop Webcam")
        self.btn_upload.config(state="disabled")
        self.btn_save.config(state="disabled")

        # Start webcam thread
        self.thread = Thread(target=self.webcam_loop, daemon=True)
        self.thread.start()

    def stop_webcam(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.btn_webcam.config(text="Start Webcam")
        self.btn_upload.config(state="normal")
        self.btn_save.config(state="normal")
        self.count_label.config(text="Webcam stopped")

    def webcam_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            count, boxes, fps = self.detect_objects_ai(frame)

            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), self.detection_color, 2)
                cv2.putText(frame, f"{self.selected_model}", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.detection_color, 2)

            # Update display
            self.update_display(frame)
            self.count_label.config(text=f"Objects Detected: {count}")
            self.fps_label.config(text=f"FPS: {fps:.1f}")
            self.last_result = frame

            # Small delay to prevent GUI freezing
            time.sleep(0.01)

    def update_display(self, frame):
        # Convert to RGB and resize for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)

        # Get canvas dimensions
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        # Maintain aspect ratio
        img_ratio = img.width / img.height
        canvas_ratio = canvas_width / canvas_height

        if canvas_ratio > img_ratio:
            new_height = canvas_height
            new_width = int(new_height * img_ratio)
        else:
            new_width = canvas_width
            new_height = int(new_width / img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(image=img)

        # Clear canvas and display image
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            anchor="center",
            image=self.photo
        )

    def save_result(self):
        if hasattr(self, 'last_result'):
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")]
            )
            if file_path:
                cv2.imwrite(file_path, self.last_result)
                messagebox.showinfo("Success", "Image saved successfully!")

    def on_closing(self):
        self.stop_webcam()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AICounterApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()