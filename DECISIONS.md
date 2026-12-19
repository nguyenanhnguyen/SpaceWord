# DECISIONS – SpaceWord

Mỗi quyết định thiết kế ghi một mục. Trạng thái **ĐỀ XUẤT, CHƯA DUYỆT** nghĩa là Claude đề xuất khi viết code ngày 19/12/2026; người dùng duyệt hoặc sửa. Không sửa lịch sử: muốn đổi thì thêm mục mới.

---

### D1. Dùng nnterp 2.0.0 và tự viết Patchscopes. ĐỀ XUẤT, CHƯA DUYỆT
nnterp 2.x đã bỏ `patchscope_lens` và `logit_lens`. Code tự cài Patchscopes trên `layers[i].layer_output`, xem `src/spaceword/patchscopes.py`.

Kèm theo: CLAUDE.md mục 5 cần cập nhật, vì nnterp không còn Patchscope có sẵn, và mốc lỗi đã chuyển thành transformers ≥ 5.19. Claude **không tự sửa** CLAUDE.md.

### D2. Vá vào lớp nào của lần chạy đích. ĐỀ XUẤT, CHƯA DUYỆT
Mặc định `target_layer: 0`, tức ghi đè embedding đầu vào, giống code Kaplan. Nên chạy thêm `"same"` (vá vào cùng lớp nguồn) và báo cáo cả hai. Lý do: cả hai bài đều không nói rõ chuyện này.

### D3. Tiêu chí thành công. ĐỀ XUẤT, CHƯA DUYỆT
Sinh 10 token greedy, rồi kiểm tra chuỗi đích có xuất hiện **nguyên từ** không (không phân biệt hoa thường, sau khi chuẩn hóa NFC), theo Gren et al. Lưu thêm việc từng âm tiết có xuất hiện riêng không. Mọi chuỗi sinh ra được lưu nguyên trong `generations.jsonl` để kiểm tra lại.

### D4. Đối chứng. ĐỀ XUẤT, CHƯA DUYỆT
- `cross_boundary`: hai từ đơn âm tiết đứng cạnh nhau "A B" mà "A B" không có trong lexicon.
  - Lexicon gồm mọi từ đa âm tiết của VTB (cả 3 tập) và TueCL. Khi có VLSP và NIIVTB thì thêm vào.
  - Có lưu `syntactically_linked`, để tách cặp có quan hệ cú pháp (ví dụ "ăn cơm") khỏi cặp ngẫu nhiên.
- `isolated_last`: đọc ra từ âm tiết cuối **đứng một mình**. Cách này đo "tiên nghiệm": mô hình nhìn thấy "sinh" thì có tự sinh ra "học sinh" không, khi chưa thấy "học".
- Tiếng Anh: phi từ theo cách xáo của Kaplan.
- **Vấn đề mở:** tần suất của từ thật và của cặp đối chứng khác nhau. Có lưu `target_freq` và `syllable_freq` để ghép cặp theo tần suất khi phân tích, nhưng cách ghép cặp chưa chốt.

### D5. Lọc item. ĐỀ XUẤT, CHƯA DUYỆT
- Loại PUNCT, SYM, NUM, PROPN, X.
- Bỏ 3 token đầu câu (`min_position: 3`).
- Mỗi âm tiết phải qua bộ lọc âm vị học tiếng Việt, để loại từ ngoại lai như "Internet".
- Mỗi chuỗi đích chỉ giữ một lần xuất hiện, chọn ngẫu nhiên có seed. Tối đa 2 item mỗi câu.
- Lấy 500 từ và 500 đối chứng.

### D6. Kiểu bỏ dấu. ĐỀ XUẤT, CHƯA DUYỆT
NFC không gộp "hòa" với "hoà". Giữ nguyên như trong corpus, có hàm `tone_placement_style` để đánh dấu. Nếu VLSP và UD dùng hai kiểu khác nhau thì khi so lexicon cần quyết định có quy về một kiểu hay không.

### D7. Bố cục package. ĐỀ XUẤT, CHƯA DUYỆT
Dùng `src/spaceword/...`, cài bằng `pip install -e .`, thay cho các file rời trong `src/` như gợi ý ở CLAUDE.md mục 10. Lý do: tránh trùng tên module, và import được ổn định từ cả scripts lẫn tests.

### D8. Kiểm tra công cụ tiếng Anh theo giao thức Gren. ĐỀ XUẤT, CHƯA DUYỆT
Kaplan không có số cho Qwen. Gren có số cho Qwen2.5-0.5B, 1.5B, 3B và 7B (PUD tiếng Anh), nên tái hiện trên UD English-PUD với cùng câu nhắc và cùng tiêu chí. Các thí nghiệm của Kaplan vẫn chạy được: probe k-NN từ/phi từ, và câu nhắc `en_repeat_twice` / `en_xxxx`.

### D9. Rủi ro: Qwen2.5-0.5B có thể quá yếu để làm phép đọc. CẦN NGƯỜI DÙNG QUYẾT
Gren báo truy hồi tích luỹ tiếng Anh chỉ **0,12** với 0.5B, so với 0,74 với 1.5B. Nếu tái hiện ra con số tương tự, kết quả âm tính trên tiếng Việt ở 0.5B sẽ không kết luận được gì.

Các phương án, Claude **không** tự chọn:
- (a) Giữ 0.5B làm kiểm tra công cụ, dùng 1.5B ở bf16 cho tiếng Việt. Ước tính khoảng 3,1 GB trọng số, sát giới hạn 4 GB, **chưa chạy thử**.
- (b) Chuyển sang server sớm hơn.
- (c) Thử phép đọc khác ngoài Patchscopes cho 0.5B, ví dụ probe.

### D10. Câu nhắc tiếng Việt. CẦN NGƯỜI DÙNG DUYỆT
Bản nháp do Claude dịch: `"Lặp lại từ sau: X, X, X,"` và `"Lặp lại từ này hai lần: 1) X 2)"`. Gren dùng người bản ngữ để dịch, nên bạn cần duyệt hoặc sửa hai câu này.

### D11. Độ chính xác số. ĐỀ XUẤT, CHƯA DUYỆT
0.5B chạy float32 (khoảng 2 GB), để `sanity_check` so khớp chính xác với HF. Mô hình lớn hơn chạy bf16, khi đó `sanity_check` bị bỏ qua và việc này được ghi lại.

### D12. Quy ước chỉ số lớp. ĐỀ XUẤT, CHƯA DUYỆT
Lớp 0 là đầu ra embedding. Lớp l ≥ 1 là đầu ra của block l−1. Mô hình có L block thì có L+1 "lớp", giống `output_hidden_states` của HF, trừ lớp cuối: ở đây là residual thô, còn HF đã qua norm.

### D13. RQ2: "biểu diễn chuẩn" cho từ tiếng Việt. MỞ
Canonicity của Busigin & Pinter cần một phiên bản một token của từ, mà từ đa âm tiết tiếng Việt không có. Các ứng viên:
- trạng thái ẩn của từ trong câu nhắc định nghĩa;
- trung bình theo nhiều ngữ cảnh;
- bản dịch tiếng Anh một token, như "student" cho "học sinh".

Cần bàn trước khi làm Giai đoạn 2.
