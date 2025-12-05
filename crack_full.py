import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage


class CrackDetectionSystem:
    def __init__(self, image_path):
        """Khởi tạo hệ thống với đường dẫn ảnh"""
        self.image = cv2.imread(image_path)

        if self.image is None:
            raise FileNotFoundError(
                f"Không thể đọc ảnh tại đường dẫn: {image_path}"
            )

        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.edges = None
        self.cracks = []
        self.total_crack_area = 0
        self.method_name = ""

    def preprocess_image(self):
        """Tiền xử lý ảnh để tăng cường độ tương phản"""
        # Làm mịn ảnh, giảm nhiễu
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        # tăng tương phản
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        return enhanced

    def detect_edges_sobel(self, ksize=3):
        """Phát hiện biên bằng thuật toán Sobel"""
        self.method_name = "Sobel"
        preprocessed = self.preprocess_image()

        sobel_x = cv2.Sobel(preprocessed, cv2.CV_64F, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(preprocessed, cv2.CV_64F, 0, 1, ksize=ksize)
        sobel_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        sobel_magnitude = np.uint8(sobel_magnitude * 255 / sobel_magnitude.max())
        # làm dày biên Giãn nở biên
        # Chuyển ảnh gradient (mức xám) thành ảnh nhị phân 0–255 để làm rõ biên
        _, self.edges = cv2.threshold(sobel_magnitude, 50, 255, cv2.THRESH_BINARY)
        # tạo ma trận 3x3 full 1
        kernel = np.ones((3, 3), np.uint8)
        # dày biên
        self.edges = cv2.dilate(self.edges, kernel, iterations=1)
        # kích thước ma trận mới vẫn như cũ
        return self.edges

    def detect_edges_canny(self, low_threshold=50, high_threshold=150):
        """Phát hiện biên bằng thuật toán Canny"""
        self.method_name = "Canny"
        preprocessed = self.preprocess_image()
        # b1 GAUSSIAN BLUR (làm mượt để giảm nhiễu)
        # b2 tÍNH GRADIENT (bằng Sobel)
        # b3 tính độ lớn gradient (|G|)
        # b4 tính ma trận hướng lấy arctan từng số trong ma trận gy chia gx ra được ma trận theta gọi là ma trận hướng
        # b5 Giữ lại pixel sắc nhất trên hướng biên → loại hai bên → biên mảnh
        # <50 bỏ 50<x<150 -> yếu , >150 mạnh, quyết định pixel nào là biên mạnh, biên yếu, không phải biên
        # b7 giữ lại biên mạnh và biên yếu nếu biên yếu nối với biên mạnh
        self.edges = cv2.Canny(preprocessed, low_threshold, high_threshold)

        kernel = np.ones((3, 3), np.uint8)
        self.edges = cv2.dilate(self.edges, kernel, iterations=1)
        return self.edges

    def detect_edges_prewitt(self, threshold=50):
        """Phát hiện biên bằng thuật toán Prewitt"""
        # Phù hợp ảnh rõ, ít nhiễu, khả năng phát hiện biên yếu hơn
        self.method_name = "Prewitt"
        preprocessed = self.preprocess_image()

        prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

        edge_x = ndimage.convolve(preprocessed.astype(float), prewitt_x)
        edge_y = ndimage.convolve(preprocessed.astype(float), prewitt_y)
        prewitt_magnitude = np.sqrt(edge_x ** 2 + edge_y ** 2)
        prewitt_magnitude = np.uint8(prewitt_magnitude * 255 / prewitt_magnitude.max())

        _, self.edges = cv2.threshold(prewitt_magnitude, threshold, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        self.edges = cv2.dilate(self.edges, kernel, iterations=1)
        return self.edges

    def segment_and_measure_cracks(self):
        """Phân vùng và đo diện tích các vết nứt"""
        if self.edges is None:
            raise ValueError("Chưa phát hiện biên. Hãy gọi một trong các hàm detect_edges_* trước.")
        # tạo ra các vùng liên thông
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

        self.total_crack_area = sum(c['area'] for c in self.cracks)
        self.cracks.sort(key=lambda c: c['area'], reverse=True)
        # mỗi vùng nứt được lưu thành một dictionary
        return self.cracks

    def evaluate_severity(self):
        """Đánh giá mức độ nghiêm trọng của vết nứt"""
        if not self.cracks:
            self.segment_and_measure_cracks()
        # tính tổng số pixel ảnh
        total_pixels = self.gray.shape[0] * self.gray.shape[1]
        # Tỷ lệ diện tích vết nứt so với toàn ảnh
        crack_percentage = (self.total_crack_area / total_pixels) * 100

        if crack_percentage < 0.5:
            severity = "THẤP"
            quality = "ĐẠT"
            recommendation = "Sản phẩm có thể sử dụng, theo dõi định kỳ"
        elif crack_percentage < 1.5:
            severity = "TRUNG BÌNH"
            quality = "CẦN KIỂM TRA"
            recommendation = "Cần kiểm tra kỹ thuật, có thể cần xử lý bề mặt"
        else:
            severity = "CAO"
            quality = "KHÔNG ĐẠT"
            recommendation = "Loại bỏ sản phẩm hoặc sửa chữa ngay lập tức"

        return {
            'total_cracks': len(self.cracks),
            'total_area': self.total_crack_area,
            'percentage': crack_percentage,
            'severity': severity,
            'quality_status': quality,
            'recommendation': recommendation
        }

    def visualize_results(self):
        """Hiển thị kết quả trực quan"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Ảnh gốc")
        axes[0].axis("off")

        axes[1].imshow(self.edges, cmap='gray')
        axes[1].set_title(f"Ảnh biên ({self.method_name})")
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
        filename = f"crack_detection_{self.method_name.lower()}_result.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Đã lưu kết quả vào {filename}")

    def generate_report(self):
        """Tạo báo cáo chi tiết"""
        evaluation = self.evaluate_severity()

        print("=" * 80)
        print(f"BÁO CÁO PHÁT HIỆN VÀ ĐÁNH GIÁ VẾT NỨT - PHƯƠNG PHÁP {self.method_name.upper()}")
        print("=" * 80)
        print()

        print("1. THÔNG TIN CHUNG:")
        print(f"   - Kích thước ảnh: {self.image.shape[1]} x {self.image.shape[0]} pixels")
        print(f"   - Tổng số vết nứt phát hiện: {evaluation['total_cracks']} vết")
        print(f"   - Tổng diện tích vết nứt: {evaluation['total_area']:.2f} pixel²")
        print(f"   - Tỷ lệ vết nứt/tổng diện tích: {evaluation['percentage']:.2f}%")
        print()

        print("2. ĐÁNH GIÁ MỨC ĐỘ NGHIÊM TRỌNG:")
        print(f"   - Mức độ: {evaluation['severity']}")
        print(f"   - Trạng thái chất lượng: {evaluation['quality_status']}")
        print()

        print("3. PHÂN TÍCH ẢNH HƯỞNG ĐÉN CHẤT LƯỢNG:")
        if evaluation['severity'] == "THẤP":
            print("   • Vết nứt chiếm tỷ lệ nhỏ trên bề mặt")
            print("   • Ảnh hưởng: Không đáng kể đến độ bền cấu trúc")
            print("   • Chất lượng thẩm mỹ: Ảnh hưởng nhẹ")
        elif evaluation['severity'] == "TRUNG BÌNH":
            print("   • Vết nứt có kích thước và số lượng đáng chú ý")
            print("   • Ảnh hưởng: Có thể giảm độ bền và tuổi thọ sản phẩm")
            print("   • Chất lượng thẩm mỹ: Ảnh hưởng trung bình")
            print("   • Nguy cơ: Vết nứt có thể lan rộng theo thời gian")
        else:
            print("   • Vết nứt nghiêm trọng, chiếm tỷ lệ cao")
            print("   • Ảnh hưởng: Nghiêm trọng đến độ bền cấu trúc")
            print("   • Chất lượng thẩm mỹ: Không đạt tiêu chuẩn")
            print("   • Nguy cơ: Có thể gây hỏng hóc hoặc sự cố trong quá trình sử dụng")

        print()
        print("4. KHUYẾN NGHỊ:")
        print(f"   {evaluation['recommendation']}")
        print()

        large_cracks = [c for c in self.cracks if c['area'] > 1000]
        medium_cracks = [c for c in self.cracks if 500 < c['area'] <= 1000]
        small_cracks = [c for c in self.cracks if c['area'] <= 500]

        print("5. PHÂN LOẠI THEO KÍCH THƯỚC:")
        print(f"   - Vết nứt lớn (>1000 px²): {len(large_cracks)} vết")
        print(f"   - Vết nứt trung bình (500-1000 px²): {len(medium_cracks)} vết")
        print(f"   - Vết nứt nhỏ (<500 px²): {len(small_cracks)} vết")
        print()

        print(f"6. ĐẶC ĐIỂM PHƯƠNG PHÁP {self.method_name.upper()}:")
        if self.method_name == "Sobel":
            print("   • Sử dụng kernel có trọng số để tính gradient")
            print("   • Nhạy với biên có độ dốc cao")
            print("   • Hiệu quả với nhiều loại ảnh")
        elif self.method_name == "Canny":
            print("   • Thuật toán phát hiện biên tối ưu với 3 tiêu chí")
            print("   • Sử dụng ngưỡng kép để giảm nhiễu")
            print("   • Phù hợp với phát hiện vết nứt mảnh và sắc nét")
        elif self.method_name == "Prewitt":
            print("   • Sử dụng kernel 3x3 với trọng số đều")
            print("   • Tính toán đơn giản và hiệu quả")
            print("   • Phù hợp với phát hiện biên có độ tương phản cao")
        print()

        print("7. KẾT LUẬN:")
        if evaluation['quality_status'] == "ĐẠT":
            print("   Sản phẩm ĐẠT tiêu chuẩn chất lượng, có thể đưa vào sử dụng.")
        elif evaluation['quality_status'] == "CẦN KIỂM TRA":
            print("   Sản phẩm CẦN KIỂM TRA kỹ thuật trước khi quyết định sử dụng.")
        else:
            print("   Sản phẩm KHÔNG ĐẠT tiêu chuẩn, cần xử lý hoặc loại bỏ.")

        print("=" * 80)
        print()

    def compute_gradient_statistics(self):
        """Tính gradient trước & sau Gaussian cho Sobel / Prewitt / Canny"""

        gray = self.gray

        # ====== (1) Gaussian Blur ======
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # ============================
        # SOBEL
        # ============================
        sobel_x_b = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        sobel_y_b = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        sobel_mag_b = np.sqrt(sobel_x_b ** 2 + sobel_y_b ** 2)

        sobel_x_a = cv2.Sobel(blurred, cv2.CV_64F, 1, 0)
        sobel_y_a = cv2.Sobel(blurred, cv2.CV_64F, 0, 1)
        sobel_mag_a = np.sqrt(sobel_x_a ** 2 + sobel_y_a ** 2)

        # ============================
        # PREWITT
        # ============================
        prewitt_x = np.array([[-1, 0, 1],
                              [-1, 0, 1],
                              [-1, 0, 1]], dtype=np.float32)

        prewitt_y = np.array([[-1, -1, -1],
                              [0, 0, 0],
                              [1, 1, 1]], dtype=np.float32)

        gx_b = ndimage.convolve(gray.astype(float), prewitt_x)
        gy_b = ndimage.convolve(gray.astype(float), prewitt_y)
        prewitt_mag_b = np.sqrt(gx_b ** 2 + gy_b ** 2)

        gx_a = ndimage.convolve(blurred.astype(float), prewitt_x)
        gy_a = ndimage.convolve(blurred.astype(float), prewitt_y)
        prewitt_mag_a = np.sqrt(gx_a ** 2 + gy_a ** 2)

        # ============================
        # CANNY (dựa trên gradient Sobel bên trong)
        # ============================
        canny_x_b = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        canny_y_b = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        canny_mag_b = np.sqrt(canny_x_b ** 2 + canny_y_b ** 2)

        canny_x_a = cv2.Sobel(blurred, cv2.CV_64F, 1, 0)
        canny_y_a = cv2.Sobel(blurred, cv2.CV_64F, 0, 1)
        canny_mag_a = np.sqrt(canny_x_a ** 2 + canny_y_a ** 2)

        # ============================
        # TRẢ VỀ KẾT QUẢ CHUNG
        # ============================
        return {
            "sobel": (np.mean(sobel_mag_b), np.mean(sobel_mag_a)),
            "prewitt": (np.mean(prewitt_mag_b), np.mean(prewitt_mag_a)),
            "canny": (np.mean(canny_mag_b), np.mean(canny_mag_a))
        }


def run_detection(image_path, method='sobel'):
    """
    Chạy phát hiện vết nứt với phương pháp được chọn

    Args:
        image_path: Đường dẫn đến ảnh
        method: Phương pháp phát hiện biên ('sobel', 'canny', hoặc 'prewitt')
    """
    detector = CrackDetectionSystem(image_path)

    print(f"\n{'=' * 80}")
    print(f"BẮT ĐẦU PHÁT HIỆN VẾT NỨT - PHƯƠNG PHÁP {method.upper()}")
    print(f"{'=' * 80}\n")

    # Chọn phương pháp phát hiện biên
    if method.lower() == 'sobel':
        print("Đang phát hiện biên bằng thuật toán Sobel...")
        detector.detect_edges_sobel(ksize=3)
    elif method.lower() == 'canny':
        print("Đang phát hiện biên bằng thuật toán Canny...")
        detector.detect_edges_canny(low_threshold=50, high_threshold=150)
    elif method.lower() == 'prewitt':
        print("Đang phát hiện biên bằng thuật toán Prewitt...")
        detector.detect_edges_prewitt(threshold=50)
    else:
        raise ValueError("Phương pháp không hợp lệ. Chọn 'sobel', 'canny', hoặc 'prewitt'")

    print("Đang phân vùng và đo đạc diện tích vết nứt...")
    detector.segment_and_measure_cracks()

    print("Đang đánh giá mức độ nghiêm trọng...")
    detector.evaluate_severity()

    print("\nĐang tạo hình ảnh kết quả...")
    detector.visualize_results()

    print()
    detector.generate_report()

    return detector


# Sử dụng hệ thống
if __name__ == "__main__":
    image_path = "../img/img.png"

    # Chọn phương pháp muốn chạy
    # Bỏ comment dòng nào muốn chạy

    # Chạy với Sobel
    #  run_detection(image_path, method='sobel')

    # Chạy với Canny
    # run_detection(image_path, method='canny')

    # Chạy với Prewitt
    # run_detection(image_path, method='prewitt')

    # Hoặc chạy cả 3 phương pháp để so sánh
    # for method in ['sobel', 'canny', 'prewitt']:
    #     run_detection(image_path, method=method)

    results = []

    for method in ['sobel', 'canny', 'prewitt']:
        detector = run_detection(image_path, method=method)
        eval_data = detector.evaluate_severity()

        results.append({
            "method": method.capitalize(),
            "num_cracks": eval_data["total_cracks"],
            "total_area": eval_data["total_area"],
            "percentage": eval_data["percentage"]
        })

    print("\n=== ĐÃ HOÀN THÀNH XỬ LÝ — TIẾP TỤC TẠO BIỂU ĐỒ VÀ BẢNG SO SÁNH ===")

    # ====== TẠO BẢNG SO SÁNH ======
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.axis('off')

    table_data = [
        ["Thuật toán", "Số vết nứt", "Tổng diện tích", "Tỷ lệ (%)"]
    ]

    for r in results:
        table_data.append([
            r["method"],
            r["num_cracks"],
            f"{r['total_area']:.0f}",
            f"{r['percentage']:.2f}"
        ])

    table = ax.table(
        cellText=table_data,
        loc='center',
        cellLoc='center'
    )

    table.scale(1, 2)
    plt.savefig("comparison_table.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Đã lưu bảng so sánh → comparison_table.png")

    # ====== TẠO BIỂU ĐỒ ======
    methods = [r["method"] for r in results]
    areas = [r["total_area"] for r in results]
    counts = [r["num_cracks"] for r in results]
    percentages = [r["percentage"] for r in results]

    # Biểu đồ 1: Tổng diện tích vết nứt
    plt.figure(figsize=(6, 4))
    plt.bar(methods, areas)
    plt.title("So sánh tổng diện tích vết nứt")
    plt.xlabel("Thuật toán")
    plt.ylabel("Diện tích (px²)")
    plt.savefig("comparison_area_chart.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Biểu đồ 2: Số lượng vết nứt
    plt.figure(figsize=(6, 4))
    plt.bar(methods, counts)
    plt.title("So sánh số lượng vết nứt")
    plt.xlabel("Thuật toán")
    plt.ylabel("Số lượng")
    plt.savefig("comparison_count_chart.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Biểu đồ 3: Tỷ lệ vết nứt (%)
    plt.figure(figsize=(6, 4))
    plt.bar(methods, percentages)
    plt.title("So sánh tỷ lệ vết nứt (%)")
    plt.xlabel("Thuật toán")
    plt.ylabel("Tỷ lệ (%)")
    plt.savefig("comparison_percentage_chart.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("Đã tạo xong các biểu đồ so sánh!")

    # ====== TẠO BIỂU ĐỒ GRADIENT TRƯỚC & SAU GAUSSIAN ======

    print("\n=== TÍNH TOÁN GRADIENT TRƯỚC & SAU GAUSSIAN (Sobel – Prewitt – Canny) ===")

    # Tính mean gradient cho cả 3 thuật toán
    detector_tmp = CrackDetectionSystem(image_path)
    gradient_data = detector_tmp.compute_gradient_statistics()

    # In kết quả ra console
    for method, (before, after) in gradient_data.items():
        print(f"{method.capitalize():<8}: Before = {before:.2f} | After = {after:.2f}")

    # Chuẩn bị dữ liệu vẽ biểu đồ
    methods = ["Sobel", "Prewitt", "Canny"]
    before_vals = [gradient_data[m.lower()][0] for m in methods]
    after_vals = [gradient_data[m.lower()][1] for m in methods]

    # Vẽ biểu đồ BEFORE / AFTER Gaussian
    plt.figure(figsize=(7, 5))
    x = np.arange(len(methods))
    width = 0.35

    plt.bar(x - width / 2, before_vals, width, label="Before Gaussian")
    plt.bar(x + width / 2, after_vals, width, label="After Gaussian")

    plt.xticks(x, methods)
    plt.ylabel("Gradient Mean Value")
    plt.title("So sánh Gradient Before/After Gaussian (Sobel – Prewitt – Canny)")
    plt.legend()

    plt.savefig("comparison_gradient_all.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("Đã lưu biểu đồ gradient → comparison_gradient_all.png")
