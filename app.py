
import tkinter as tk
from tkinter import filedialog, messagebox
from detector import detect_image, detect_video, detect_camera
import os
import random

os.makedirs("outputs/sessions", exist_ok=True)
os.makedirs("outputs/detections", exist_ok=True)

root = tk.Tk()
root.title("Object Detection Project")
root.geometry("720x520")
root.configure(bg="#111217")

header = tk.Frame(root, bg="#111217")
header.pack(fill="x", pady=12)

title_canvas = tk.Canvas(
    header,
    height=90,
    bg="#111217",
    highlightthickness=0
)
title_canvas.pack(fill="x")

for _ in range(50):
    x = random.randint(0, 720)
    y = random.randint(0, 90)
    radius = random.randint(2, 5)
    color = "#222222"

    title_canvas.create_oval(
        x-radius, y-radius,
        x+radius, y+radius,
        fill=color,
        outline=""
    )

dot_colors = [
    "#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF",
    "#9B59B6", "#72BDD8", "#FF9F1C", "#2EC4B6",
    "#E71D36", "#FFBF69"
]

num_dots = 20
canvas_width = 720

for i in range(num_dots):
    x = 30 + i * ((canvas_width - 60) // num_dots)
    y = 30 + (i % 2) * 20

    color = dot_colors[i % len(dot_colors)]

    title_canvas.create_oval(
        x-8, y-8,
        x+8, y+8,
        fill=color,
        outline=""
    )

title_canvas.create_text(
    360, 28,
    text="OBJECT DETECTION",
    fill="white",
    font=("Helvetica", 22, "bold")
)

for i in range(5):
    title_canvas.create_rectangle(
        320+i*42, 58,
        350+i*42, 78,
        outline="#2E2E2E"
    )

frame = tk.Frame(root, bg="#141517")
frame.pack(
    pady=10,
    padx=16,
    fill="both",
    expand=True
)

btn_style = {
    "font": ("Arial", 12, "bold"),
    "width": 22,
    "height": 2,
    "bd": 0
}

def pick_image():
    p = filedialog.askopenfilename(
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png")
        ]
    )

    if p:
        detect_image(p)
        messagebox.showinfo(
            "Done",
            "Image detection finished — file saved in outputs/sessions"
        )


def pick_video():
    p = filedialog.askopenfilename(
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov")
        ]
    )

    if p:
        detect_video(p)
        messagebox.showinfo(
            "Done",
            "Video detection finished"
        )


tk.Button(
    frame,
    text="Detect Image",
    bg="#2E86AB",
    fg="white",
    command=pick_image,
    **btn_style
).pack(pady=10)

tk.Button(
    frame,
    text="Detect Video",
    bg="#1ABC9C",
    fg="white",
    command=pick_video,
    **btn_style
).pack(pady=10)

tk.Button(
    frame,
    text="Real-Time Camera",
    bg="#E67E22",
    fg="white",
    command=detect_camera,
    **btn_style
).pack(pady=10)


def open_logs():
    folder = os.path.abspath("outputs/sessions")

    try:
        os.startfile(folder)
    except Exception:
        messagebox.showinfo("Logs folder", folder)


tk.Button(
    frame,
    text="Open Logs Folder",
    bg="#8E44AD",
    fg="white",
    command=open_logs,
    **btn_style
).pack(pady=10)


tk.Label(
    frame,
    text="Press 'q' in video/camera window to stop a run.",
    bg="#141517",
    fg="#BBBBBB"
).pack(pady=6)


root.mainloop()
