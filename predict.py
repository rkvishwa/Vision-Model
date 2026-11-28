import json
from PIL import Image, ImageOps
from lib import MLP

model = MLP(784, [16, 16, 10])

with open("mnist_weights.json", "r") as f:
    saved_weights = json.load(f)
    
for p, val in zip(model.parameters(), saved_weights):
    p.data = val
    
def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")
    
    img= ImageOps.invert(img)
    
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    pixels = [px / 255.0 for px in img.getdata()]
    
    max_px = max(pixels) if max(pixels) > 0 else 1.0
    cleaned = [
        0.0 if (px / max_px) < 0.35 else min(1.0, (px / max_px) * 1.2) for px in pixels
    ]
    
    debug_image = Image.new("L", (28, 28))
    debug_image.putdata([int(px * 255) for px in cleaned])
    debug_image.save("model_input_preview.png")
    
    return cleaned

input_pixels = preprocess_image("my_digits.jpg")
outputs = model(input_pixels)
scores = [out.data for out in outputs]

predicted_digit = scores.index(max(scores))
print(f"Predicted Digit: {predicted_digit}")
print(f"Raw scores per digits 0-9:")
for digit, score in enumerate(scores):
    print(f"    {digit}: {score:.4f}")