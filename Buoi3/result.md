### Assignment 3
Sử dụng hàm independent_columns để loại trừ các thuộc tính tuyến tính phụ thuộc. Hàm bắt đầu từ cột bias, thêm lần lượt từng cột và chỉ giữ cột nào làm tăng rank của ma trận.  
Kết quả loại 1 cột là search_keyword_Web developer. Lý do là vì các cột one-hot của search_keyword có tổng mỗi dòng bằng 1, trùng với cột bias. Số cột (kể cả bias) giảm từ 13 xuống 12, bằng với rank = 12.

Dữ liệu gốc:
mse: 0.1287 |
rmse: 0.3587 |
mae: 0.2818 |
r2 score: 0.6138 |

Sau khi bỏ cột:
mse: 0.1287 |
rmse: 0.3587 |
mae: 0.2818 |
r2 score: 0.6138 |

**- Nhận xét:**  
Kết quả không đổi vì cột bị loại không mang thêm thông tin.  

### Assignment 4
LinearRegression:
mse: 0.1287 |
rmse: 0.3587 |
mae: 0.2818 |
r2 score: 0.6138 |

Scikit-learn:
mse: 0.1287 |
rmse: 0.3587 |
mae: 0.2818 |
r2 score: 0.6138 |

**- Nhận xét:**  
Kết quả cho thấy mô hình tự cài đặt hoạt động đúng, kết quả MSE = 0.1287, RMSE = 0.3587, MAE = 0.2818, R² = 0.6138 hoàn toàn trùng khớp.  
Hạn chế dữ liệu: phần lớn mức lương do Azuna ước tính, không hoàn toàn là lương thị trường. Ngoài ra, mô hình tuyến tính với ít đặc trưng liên chưa nắm được các yếu tố quan trọng như kỹ năng hay số năm kinh nghiệm.