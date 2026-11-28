import json
from PIL import Image, ImageOps, ImageFilter
from lib import MLP

model = MLP(784, [32, 32, 10])

with open("mnist_weights.json", "r") as f:
    saved_weights = json.load(f)
    
for p, val in zip(model.parameters(), saved_weights):
    p.data = val
    
def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")
    img= ImageOps.invert(img)
    pixels = [px / 255.0 for px in img.getdata()]
    max_px = max(pixels) if max(pixels) > 0 else 1.0
    cleaned = [
        0 if (px / max_px) < 0.35 else int(min(1.0, (px / max_px) * 1.2) * 255) for px in pixels
    ]
    
    img.putdata(cleaned)
    
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
        
    max_side = max(img.size)
    img = ImageOps.pad(img, (max_side, max_side), color=0)
    img = img.resize((20, 20), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.MaxFilter(3))
    
    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(img, (4, 4))
    
    canvas.save("model_input_preview.png")
    return [px / 255.0 for px in canvas.getdata()]

input_pixels = preprocess_image("my_digits.jpg")
outputs = model(input_pixels)
scores = [out.data for out in outputs]

predicted_digit = scores.index(max(scores))
print(f"Predicted Digit: {predicted_digit}")
print(f"Raw scores per digits 0-9:")
for digit, score in enumerate(scores):
    print(f"    {digit}: {score:.4f}")