from PIL import Image, ImageDraw, ImageFont
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

image = Image.new("RGB", (1200, 260), "white")
draw = ImageDraw.Draw(image)

font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 48)

draw.text(
    (40, 70),
    "CERTIFICATE ID: TEST-2026-001",
    fill="black",
    font=font
)

image.save("ocr_test.png")

result = pytesseract.image_to_string(image, lang="eng")
print("OCR RESULT:")
print(result)
