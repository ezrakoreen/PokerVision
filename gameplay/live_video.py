import cv2
import numpy as np
import time

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect

def line_intersection(line1, line2):
    # line: (x1, y1, x2, y2)
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    denom = (x1 - x2)*(y3 - y4) - (y1 - y2)*(x3 - x4)
    if denom == 0:
        return None
    px = ((x1*y2 - y1*x2)*(x3 - x4) - (x1 - x2)*(x3*y4 - y3*x4)) / denom
    py = ((x1*y2 - y1*x2)*(y3 - y4) - (y1 - y2)*(x3*y4 - y3*x4)) / denom
    return [px, py]

def scan_frame_hough(frame):
    orig = frame.copy()
    h, w = frame.shape[:2]
    
    # Resize if image is too large
    max_dimension = 1500
    scale = min(1.0, max_dimension / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale)
        orig = frame.copy()
        h, w = frame.shape[:2]
    
    # Preprocess
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # Remove noise while preserving edges
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    
    # Get binary image using adaptive thresholding
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 11, 2)
    
    # Edge detection with optimized parameters
    sigma = 0.33
    median = np.median(gray)
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    edged = cv2.Canny(gray, lower, upper)
    
    # Enhance edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    
    # Find contours first
    contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Get the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 0.05 * h * w:  # At least 5% of image area
            # Get approximate polygon
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            if len(approx) == 4:
                # If we found a valid quadrilateral, use these points
                pts = approx.reshape(4, 2).astype('float32')
                rect = order_points(pts)
                (tl, tr, br, bl) = rect
                maxW = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
                maxH = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
                dst = np.array([[0,0],[maxW-1,0],[maxW-1,maxH-1],[0,maxH-1]], dtype="float32")
                M = cv2.getPerspectiveTransform(rect, dst)
                warp = cv2.warpPerspective(orig, M, (maxW, maxH))
                gray_warp = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
                scanned = cv2.adaptiveThreshold(gray_warp, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2)
                return scanned
    
    # If contour method fails, try Hough lines as backup
    # Dilate edges to connect gaps
    closed = cv2.dilate(closed, kernel, iterations=2)
    # Hough transform with more lenient parameters
    min_line_length = int(min(w,h) * 0.25)  # Even more reduced to detect shorter lines
    max_line_gap = int(min(w,h) * 0.1)     # Increased gap tolerance
    
    # Try multiple thresholds if initial detection fails
    thresholds = [80, 60, 40]  # More lenient thresholds
    angles = [np.pi/180]  # Default angle resolution
    
    lines = None
    for threshold in thresholds:
        for angle in angles:
            lines = cv2.HoughLinesP(closed, rho=1, theta=angle,
                                  threshold=threshold,
                                  minLineLength=min_line_length,
                                  maxLineGap=max_line_gap)
            if lines is not None and len(lines) >= 4:
                # Draw the lines for debugging
                debug = orig.copy()
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    cv2.line(debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.imshow("Debug Lines", debug)
                break
        if lines is not None and len(lines) >= 4:
            break
            
    if lines is None:
        return None
    # Separate lines by orientation
    horizontals = []
    verticals = []
    for l in lines[:,0]:
        x1, y1, x2, y2 = l
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        length = np.hypot(x2 - x1, y2 - y1)
        if abs(angle) < 10 or abs(angle) > 170:
            if length > w * 0.5:
                horizontals.append((x1, y1, x2, y2))
        elif abs(angle - 90) < 10 or abs(angle + 90) < 10:
            if length > h * 0.5:
                verticals.append((x1, y1, x2, y2))
    if len(horizontals) < 2 or len(verticals) < 2:
        return None
    # Find top & bottom horizontal lines
    horizontals_sorted = sorted(horizontals, key=lambda l: (l[1]+l[3])/2)
    top = horizontals_sorted[0]
    bottom = horizontals_sorted[-1]
    # Find left & right vertical lines
    verticals_sorted = sorted(verticals, key=lambda l: (l[0]+l[2])/2)
    left = verticals_sorted[0]
    right = verticals_sorted[-1]
    # Compute intersections
    tl = line_intersection(top, left)
    tr = line_intersection(top, right)
    br = line_intersection(bottom, right)
    bl = line_intersection(bottom, left)
    if None in (tl, tr, br, bl):
        return None
    pts = np.array([tl, tr, br, bl], dtype="float32")
    # Warp
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    maxW = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    maxH = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0,0],[maxW-1,0],[maxW-1,maxH-1],[0,maxH-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(orig, M, (maxW, maxH))
    gray_warp = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(gray_warp, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    return scanned

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open camera")
        return
    print("Press 'c' to capture & save scan, 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Live Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            scan = scan_frame_hough(frame)
            if scan is not None:
                fname = f"scan_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(fname, scan)
                print(f"✅ Saved scan to {fname}")
                cv2.imshow("Scanned", scan)
            else:
                print("⚠️ No document found. Adjust position/lighting.")
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()