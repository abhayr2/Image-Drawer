import cv2
import numpy as np

def extract_pencil(pencil_icon_path):
    # Load the pencil image
    pencil_icon = cv2.imread(pencil_icon_path)

    # Convert to HSV color space for better color segmentation
    hsv = cv2.cvtColor(pencil_icon, cv2.COLOR_BGR2HSV)

    # Define the color range for the background (light beige)
    lower_background = np.array([15, 20, 180])  # Adjust based on the background color
    upper_background = np.array([35, 100, 255])

    # Create a mask for the background
    background_mask = cv2.inRange(hsv, lower_background, upper_background)

    # Invert the mask to isolate the pencil
    pencil_mask = cv2.bitwise_not(background_mask)

    # Apply the mask to the original image
    pencil = cv2.bitwise_and(pencil_icon, pencil_icon, mask=pencil_mask)

    # Ensure the alpha channel has the same size as the pencil image
    alpha = pencil_mask.astype(np.uint8)  # Ensure alpha is uint8
    alpha = cv2.resize(alpha, (pencil.shape[1], pencil.shape[0]), interpolation=cv2.INTER_AREA)

    # Merge the RGB channels and alpha channel into one image
    pencil_with_alpha = cv2.merge((pencil[..., 0], pencil[..., 1], pencil[..., 2], alpha))

    return pencil_with_alpha

def create_video(image_path, output_video, pencil_icon_path):
    # Extract the pencil with transparency
    pencil_icon_with_alpha = extract_pencil(pencil_icon_path)

    # Resize the pencil icon
    pencil_icon_with_alpha = cv2.resize(pencil_icon_with_alpha, (50, 50), interpolation=cv2.INTER_AREA)

    # Load the main image
    image = cv2.imread(image_path)

    # Get dimensions
    height, width, _ = image.shape

    # Convert image to grayscale to detect edges
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # Create a mask for drawing animation
    border = np.zeros_like(edges)

    # Video writer setup
    fps = 30
    video = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    # Pencil drawing animation
    y_indices, x_indices = np.where(edges != 0)
    num_points = len(y_indices)
    step = max(1, num_points // (fps * 10))  # Animation lasts 2 seconds
    for i in range(0, num_points, step):
        # Draw the current points
        for j in range(i, min(i + step, num_points)):
            border[y_indices[j], x_indices[j]] = 255

        # Convert border to BGR
        border_bgr = cv2.cvtColor(border, cv2.COLOR_GRAY2BGR)

        # Add pencil icon near the latest drawn point
        if i < num_points:
            y, x = y_indices[min(i + step, num_points - 1)], x_indices[min(i + step, num_points - 1)]
            y, x = min(max(0, y - 25), height - 50), min(max(0, x - 25), width - 50)
            overlay = border_bgr.copy()
            for c in range(3):
                overlay[y:y + 50, x:x + 50, c] = (
                    overlay[y:y + 50, x:x + 50, c] * (1 - pencil_icon_with_alpha[..., 3] / 255.0) +
                    pencil_icon_with_alpha[..., c] * (pencil_icon_with_alpha[..., 3] / 255.0)
                )
            border_bgr = overlay

        video.write(border_bgr)

    # Fading animation
    for alpha in np.linspace(0, 1, fps * 5):
        frame = cv2.addWeighted(border_bgr, 1 - alpha, image, alpha, 0)
        video.write(frame)

    # Release video writer
    video.release()
    print(f"Video saved as {output_video}")

# Usage
create_video('bmw_blue.jpg', 'bmw_video.mp4', 'pencil_icon.jpg')
