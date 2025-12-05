import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage


class CrackDetectionSystem:
    def __init__(self, image_path):
        self.image = cv2.imread(image_path)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.edges = None
        self.cracks = []

    def preprocess_image(self):
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        return enhanced

    def detect_edges_sobel(self, ksize=3):
        preprocessed = self.preprocess_image()
        sobel_x = cv2.Sobel(preprocessed, cv2.CV_64F, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(preprocessed, cv2.CV_64F, 0, 1, ksize=ksize)
        sobel_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        sobel_magnitude = np.uint8(sobel_magnitude * 255 / sobel_magnitude.max())
        _, self.edges = cv2.threshold(sobel_magnitude, 50, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        self.edges = cv2.dilate(self.edges, kernel, iterations=1)
        return self.edges

    def segment_and_measure_cracks(self):
        so_vung_lt, __, stats, _ = cv2.connectedComponentsWithStats(self.edges, connectivity=8)
        self.cracks = []

        for i in range(1, so_vung_lt):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= 50:
                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                w = stats[i, cv2.CC_STAT_WIDTH]
                h = stats[i, cv2.CC_STAT_HEIGHT]

                crack_info = {
                    'id': i,
                    'area': area,
                    'bbox': (x, y, w, h),
                }
                self.cracks.append(crack_info)
        return self.cracks


    def visualize_results(self):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Ảnh gốc")
        axes[0].axis("off")

        axes[1].imshow(self.edges, cmap='gray')
        axes[1].set_title("Ảnh biên")
        axes[1].axis("off")

        result_img = self.image.copy()
        for crack in self.cracks:
            x, y, w, h = crack['bbox']
            area = crack['area']
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(result_img, f"{area} px^2", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        axes[2].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        axes[2].set_title("Vị trí + Diện tích vết nứt")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig("crack_detection_sobel_result.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

def run_detection(image_path):
    detector = CrackDetectionSystem(image_path)
    detector.detect_edges_sobel()
    detector.segment_and_measure_cracks()
    print(f"Số lượng vết nứt phát hiện: {len(detector.cracks)}")
    detector.visualize_results()
    return detector

if __name__ == "__main__":
    run_detection("img/img.png")
