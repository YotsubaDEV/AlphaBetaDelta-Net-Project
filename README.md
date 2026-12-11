# AlphaBetaDelta-Net (ABD-Net)

**An Experimental LLM Architecture Built from Scratch in C++**

Dự án trí tuệ nhân tạo được nghiên cứu và phát triển bởi **YotsubaDEV**.

ABD-Net (Alpha Beta Delta Net) là kiến trúc mạng thần kinh do tôi tự thiết kế và triển khai bằng C++. Dự án hướng đến việc nghiên cứu, xây dựng và thử nghiệm một mô hình ngôn ngữ lớn (LLM) với hệ thống tính toán và suy luận riêng.

---

## 1. Giới thiệu

ABD-Net là dự án AI LLM đầu tiên của tôi được phát triển bằng C++.

Thay vì phụ thuộc hoàn toàn vào các framework AI có sẵn, dự án tập trung vào việc tự triển khai các thành phần tính toán cần thiết, nghiên cứu cách tổ chức dữ liệu và xây dựng kiến trúc mạng thần kinh theo thiết kế riêng.

Mục tiêu của dự án không chỉ là tạo ra một mô hình AI có khả năng xử lý ngôn ngữ, mà còn là hiểu rõ cách các thành phần bên trong hoạt động.

## 2. Công nghệ sử dụng

- **Programming Language:** C++
- **Architecture:** ABD-Net (Alpha Beta Delta Net)
- **Data Structure:** `std::vector`, `std::mdspan`
- **Numerical Computation:** C++ Standard Library
- **Parallel Execution:** C++ Execution Policies

## 3. Các thành phần tính toán

Mã nguồn hiện tại đang triển khai và thử nghiệm các phép toán nền tảng:

| Thành phần | Chức năng |
|---|---|
| RMSNorm | Chuẩn hóa dữ liệu |
| L2 Normalization | Chuẩn hóa vector |
| Matrix Multiplication | Phép nhân ma trận |
| Softmax | Chuyển đổi thành phân phối xác suất |
| SiLU | Hàm kích hoạt |
| Softplus | Hàm kích hoạt |
| Outer Product | Tích ngoài hai vector |
| Conv1D | Tích chập một chiều |
| RoPE | Mã hóa vị trí xoay |
| SwiGLU | Cơ chế kích hoạt cho mạng FFN |

Các thành phần được triển khai nhằm phục vụ quá trình xây dựng và thử nghiệm hệ thống AI.

## 4. Định hướng phát triển

ABD-Net được phát triển theo hướng nghiên cứu và thử nghiệm kiến trúc riêng.

Các mục tiêu tiếp theo:

- Hoàn thiện các thành phần tính toán.
- Phát triển các thành phần cốt lõi của kiến trúc ABD-Net.
- Xây dựng hệ thống suy luận bằng C++.
- Kiểm tra tính chính xác và độ ổn định của các phép toán.
- Nghiên cứu hiệu suất tính toán và khả năng tối ưu tài nguyên.

## 5. Trạng thái dự án

**Status:** Under Development

ABD-Net vẫn đang trong quá trình phát triển. Các thành phần được bổ sung và kiểm tra từng bước trước khi tích hợp vào hệ thống hoàn chỉnh.

## 6. Tác giả

**YotsubaDEV**

- GitHub: [@YotsubaDEV](https://github.com/YotsubaDEV)
- Project: AlphaBetaDelta-Net-Project

---

*Built with C++ | Designed independently | Developed by YotsubaDEV*

