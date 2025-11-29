import cv2
import numpy as np
import os

# ========================
# 1. HÀM ĐỌC / GHI DỮ LIỆU
# ========================

def load_image_from_file(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return img

def load_image_from_csv(path):
    """
    CSV chứa ma trận số. Ta chuẩn hóa về [0,255] và ép kiểu uint8.
    """
    data = np.loadtxt(path, delimiter=',')
    data = data.astype(np.float32)
    mn, mx = data.min(), data.max()
    if mx - mn < 1e-6:
        norm = np.zeros_like(data, dtype=np.uint8)
    else:
        norm = (255 * (data - mn) / (mx - mn)).astype(np.uint8)
    # Chuyển thành ảnh xám
    return norm

def save_image_to_csv(img, path):
    """
    Lưu ma trận mức xám ra CSV.
    Nếu là ảnh màu, chuyển sang xám trước.
    """
    if len(img.shape) == 3:  # màu
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    np.savetxt(path, gray, fmt='%d', delimiter=',')

# =========================
# 2. CÁC HÀM PHÁT HIỆN BIÊN
# =========================

def preprocess_to_gray(img, blur_ksize=5):
    """
    Chuyển sang xám + làm mịn (Gaussian) theo chương 2.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    gray_blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 1)
    return gray_blur

def edge_sobel(gray):
    """
    Gradient theo x, y bằng Sobel, sau đó tính độ lớn gradient.
    """
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(grad_x, grad_y)
    sobel = cv2.convertScaleAbs(mag)
    return sobel

def edge_laplacian(gray):
    """
    Đạo hàm bậc 2 (Laplacian).
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_abs = cv2.convertScaleAbs(lap)
    return lap_abs

def edge_canny(gray, low_thresh=50, high_thresh=150):
    """
    Canny: đã làm mịn trước trong preprocess_to_gray.
    """
    edges = cv2.Canny(gray, low_thresh, high_thresh)
    return edges

# =====================================
# 3. ỨNG DỤNG: PHÁT HIỆN & ĐẾM VẬT THỂ
# =====================================

def detect_and_count_objects_from_edges(edges, min_area=100):
    """
    edges: ảnh biên nhị phân (0/255).
    Trả về: (ảnh vẽ contour màu, số vật).
    """
    # Tìm contour từ ảnh biên
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Tạo ảnh màu để vẽ kết quả
    if len(edges.shape) == 2:
        color_result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    else:
        color_result = edges.copy()

    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue  # loại bỏ nhiễu quá nhỏ

        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(color_result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(color_result, str(count + 1), (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        count += 1

    return color_result, count

# ==========================
# 4. HÀM CHÍNH / GIAO DIỆN
# ==========================

def main():
    print("=== DE TAI: PHAT HIEN BIEN & UNG DUNG ===")
    print("1. Tải ảnh thật (JPG/PNG)")
    print("2. Tải ma trận ảnh từ CSV")
    choice = input("Chọn 1 hoặc 2: ").strip()

    if choice == '1':
        img_path = input("Nhập đường dẫn ảnh (vd: images/test.jpg): ").strip()
        img = load_image_from_file(img_path)
    elif choice == '2':
        csv_path = input("Nhập đường dẫn file CSV: ").strip()
        img_gray = load_image_from_csv(csv_path)
        # Để tiện, chuyển sang ảnh màu 3 kênh cho đồng nhất hiển thị
        img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    else:
        print("Lựa chọn không hợp lệ.")
        return

    # Tiền xử lý
    gray_blur = preprocess_to_gray(img)

    print("\nChọn thuật toán phát hiện biên:")
    print("1. Sobel")
    print("2. Laplacian")
    print("3. Canny")
    algo = input("Nhập 1/2/3: ").strip()

    if algo == '1':
        edges = edge_sobel(gray_blur)
        algo_name = "sobel"
    elif algo == '2':
        edges = edge_laplacian(gray_blur)
        algo_name = "laplacian"
    elif algo == '3':
        edges = edge_canny(gray_blur, 100, 200)
        algo_name = "canny"
    else:
        print("Lựa chọn không hợp lệ.")
        return

    # Hiển thị kết quả phát hiện biên
    cv2.imshow("Anh goc", img)
    cv2.imshow(f"Bien ({algo_name})", edges)

    # Ứng dụng: phát hiện & đếm vật
    do_detect = input("\nCo thuc hien phat hien & dem vat? (y/n): ").strip().lower()
    result_with_boxes = None
    if do_detect == 'y':
        result_with_boxes, count = detect_and_count_objects_from_edges(edges)
        print(f"--> So vat the phat hien duoc: {count}")
        cv2.imshow("Phat hien & dem vat", result_with_boxes)

    # Lưu kết quả
    save = input("\nCo muon luu ket qua ra file? (y/n): ").strip().lower()
    if save == 'y':
        out_dir = "output"
        os.makedirs(out_dir, exist_ok=True)
        edge_out_path = os.path.join(out_dir, f"edges_{algo_name}.png")
        cv2.imwrite(edge_out_path, edges)
        print(f"Da luu anh bien: {edge_out_path}")

        # Lưu CSV cho ảnh biên
        csv_out_path = os.path.join(out_dir, f"edges_{algo_name}.csv")
        save_image_to_csv(edges, csv_out_path)
        print(f"Da luu ma tran bien ra CSV: {csv_out_path}")

        if result_with_boxes is not None:
            box_out_path = os.path.join(out_dir, f"objects_{algo_name}.png")
            cv2.imwrite(box_out_path, result_with_boxes)
            print(f"Da luu anh khoanh vung vat the: {box_out_path}")

    print("\nNhan 1 phim bat ky tren cua so anh de thoat...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
