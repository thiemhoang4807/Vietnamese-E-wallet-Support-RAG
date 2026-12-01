# Nguồn dữ liệu

[`sources.jsonl`](sources.jsonl) chứa 38 URL công khai trên `www.momo.vn` được đối chiếu ngày 02/12/2026. Mỗi bản ghi gồm tiêu đề tiếng Việt, URL gốc, ngày kiểm tra, nhóm chủ đề và một hoặc nhiều đoạn diễn giải tiếng Việt do dự án biên soạn. Mỗi đoạn giữ phạm vi áp dụng được nêu trong nguồn, ví dụ hoàn khoản giữ tạm khi Grab hoặc Xanh SM hủy đơn và tiền thưởng cashback của chương trình ưu đãi.

| Nhóm | Số trang |
| --- | ---: |
| Chuyển tiền, nạp và rút ví (`transfer`) | 9 |
| Thanh toán và kiểm tra hóa đơn (`payment`) | 13 |
| Hủy giao dịch, hoàn tiền và cashback (`refund`) | 10 |
| Tra cứu và yêu cầu hỗ trợ (`support`) | 6 |

`source_id` là mã ổn định dùng trong kết quả truy xuất và bộ câu hỏi đánh giá. Khi cập nhật một trang, giữ nguyên mã nếu chủ đề chính vẫn còn, đối chiếu nội dung với URL và cập nhật `retrieved_at`. Một số URL cũ giữ tên đường dẫn khác tiêu đề hiện tại, chẳng hạn trang về người nhận chưa đăng ký MoMo. Trong các trường hợp đó, bản ghi bám theo nội dung mà nguồn hiện hiển thị.

Các mốc thời gian gắn với từng nguồn và tình huống cụ thể. Dữ liệu không chứa hồ sơ giao dịch hoặc thông tin tài khoản cá nhân. Các tài liệu gốc thuộc về đơn vị xuất bản tương ứng.
