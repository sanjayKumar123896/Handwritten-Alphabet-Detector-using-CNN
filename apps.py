
import tkinter as tk
from tkinter import messagebox
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw

# Load trained CNN model
model = tf.keras.models.load_model("model/alphabet_cnn.keras")

# Colors
BG = "#101827"
PANEL = "#1E293B"
BLUE = "#2563EB"
WHITE = "#FFFFFF"
GREEN = "#22C55E"
TEXT = "#CBD5E1"

# Main window
root = tk.Tk()
root.title("Handwritten Alphabet Detector")
root.geometry("950x700")
root.configure(bg=BG)
root.resizable(False, False)

# Header
header = tk.Frame(root, bg=BG)
header.pack(fill="x", pady=20)

tk.Label(
    header,
    text="HANDWRITTEN ALPHABET DETECTOR",
    font=("Arial", 24, "bold"),
    bg=BG,
    fg=WHITE
).pack()

tk.Label(
    header,
    text="AI-Powered Alphabet Recognition using CNN",
    font=("Arial", 12),
    bg=BG,
    fg=TEXT
).pack(pady=5)

# Main content
main = tk.Frame(root, bg=BG)
main.pack(pady=15)

# Drawing panel
draw_panel = tk.Frame(main, bg=PANEL, padx=20, pady=20)
draw_panel.grid(row=0, column=0, padx=15)

tk.Label(
    draw_panel,
    text="DRAW YOUR ALPHABET",
    font=("Arial", 14, "bold"),
    bg=PANEL,
    fg=WHITE
).pack(pady=10)

canvas = tk.Canvas(
    draw_panel,
    width=280,
    height=280,
    bg="white",
    cursor="cross",
    highlightthickness=2,
    highlightbackground=BLUE
)
canvas.pack(pady=10)

# Drawing image
image = Image.new("L", (280, 280), 255)
draw = ImageDraw.Draw(image)

# Mouse drawing
def paint(event):
    x, y = event.x, event.y

    canvas.create_oval(
        x-8, y-8, x+8, y+8,
        fill="black",
        outline="black"
    )

    draw.ellipse(
        (x-8, y-8, x+8, y+8),
        fill=0
    )

canvas.bind("<B1-Motion>", paint)

# Result panel
result_panel = tk.Frame(main, bg=PANEL, padx=25, pady=20)
result_panel.grid(row=0, column=1, padx=15, sticky="n")

tk.Label(
    result_panel,
    text="PREDICTION RESULT",
    font=("Arial", 14, "bold"),
    bg=PANEL,
    fg=WHITE
).pack(pady=10)

result_label = tk.Label(
    result_panel,
    text="?",
    font=("Arial", 65, "bold"),
    bg=PANEL,
    fg=GREEN
)
result_label.pack(pady=10)

confidence_label = tk.Label(
    result_panel,
    text="Draw a letter and click Predict",
    font=("Arial", 12),
    bg=PANEL,
    fg=TEXT
)
confidence_label.pack(pady=10)

tk.Label(
    result_panel,
    text="TOP 3 PREDICTIONS",
    font=("Arial", 12, "bold"),
    bg=PANEL,
    fg=WHITE
).pack(pady=15)

top_results = tk.Label(
    result_panel,
    text="1. --\n2. --\n3. --",
    font=("Arial", 12),
    justify="left",
    bg=PANEL,
    fg=TEXT
)
top_results.pack(pady=10)

# Prediction function
def predict():
    img_array = np.array(image)

    coords = np.argwhere(img_array < 200)

    if len(coords) == 0:
        messagebox.showwarning(
            "Warning",
            "Please draw an alphabet first!"
        )
        return

    # Crop letter
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = img_array[y_min:y_max+1, x_min:x_max+1]

    # Resize
    pil_img = Image.fromarray(cropped)
    pil_img.thumbnail((20, 20))

    # Center letter
    final_img = Image.new("L", (28, 28), 255)

    x_offset = (28 - pil_img.width) // 2
    y_offset = (28 - pil_img.height) // 2

    final_img.paste(pil_img, (x_offset, y_offset))

    # Preprocessing
    base = 255 - np.array(final_img)
    base = base.astype("float32") / 255.0

    # EMNIST orientation correction
    final_image = np.ascontiguousarray(base.T)

    input_data = final_image.reshape(1, 28, 28, 1)

    # CNN prediction
    predictions = model.predict(input_data, verbose=0)[0]

    # Top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    best_index = top_indices[0]
    alphabet = chr(best_index + 65)
    confidence = predictions[best_index] * 100

    result_label.config(text=alphabet)

    confidence_label.config(
        text=f"Confidence: {confidence:.2f}%"
    )

    result_text = ""

    for rank, index in enumerate(top_indices, start=1):
        letter = chr(index + 65)
        score = predictions[index] * 100

        result_text += f"{rank}. {letter}  -  {score:.2f}%\n"

    top_results.config(text=result_text.strip())

# Clear function
def clear_canvas():
    global image, draw

    canvas.delete("all")

    image = Image.new("L", (280, 280), 255)
    draw = ImageDraw.Draw(image)

    result_label.config(text="?")
    confidence_label.config(
        text="Draw a letter and click Predict"
    )

    top_results.config(
        text="1. --\n2. --\n3. --"
    )

# Buttons
button_frame = tk.Frame(draw_panel, bg=PANEL)
button_frame.pack(pady=15)

tk.Button(
    button_frame,
    text="PREDICT",
    command=predict,
    font=("Arial", 12, "bold"),
    bg=BLUE,
    fg=WHITE,
    width=12,
    relief="flat",
    cursor="hand2"
).grid(row=0, column=0, padx=8)

tk.Button(
    button_frame,
    text="CLEAR",
    command=clear_canvas,
    font=("Arial", 12, "bold"),
    bg="#DC2626",
    fg=WHITE,
    width=12,
    relief="flat",
    cursor="hand2"
).grid(row=0, column=1, padx=8)

# Footer
footer = tk.Frame(root, bg=BG)
footer.pack(side="bottom", fill="x", pady=15)

tk.Label(
    footer,
    text="Developed using Python | TensorFlow | CNN | Tkinter",
    font=("Arial", 11),
    bg=BG,
    fg=TEXT
).pack()

tk.Label(
    footer,
    text="Handwritten Alphabet Recognition Project",
    font=("Arial", 10),
    bg=BG,
    fg="#64748B"
).pack(pady=5)

# Run application
root.mainloop()
