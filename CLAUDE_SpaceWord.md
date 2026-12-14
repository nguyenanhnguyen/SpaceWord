# CLAUDE.md – SpaceWord

**Tên làm việc của bài:** *Words Across Spaces: Probing Syllable-to-Word Composition in LLMs for Vietnamese*
(tiêu đề chính thức sẽ chốt sau khi có kết quả)

> Đặt file này ở thư mục gốc của repo với tên `CLAUDE.md`.
> Trả lời người dùng bằng **tiếng Việt**. Code, tên biến và commit message viết bằng tiếng Anh.

## 1. Dự án là gì

Nghiên cứu khả năng diễn giải cơ chế (mechanistic interpretability): bên trong một LLM, các **âm tiết tiếng Việt cách nhau bởi dấu cách** có được ghép thành biểu diễn của **từ đa âm tiết** không? Ví dụ: trạng thái ẩn tại "sinh" trong "học sinh" có chứa thông tin về cả từ "học sinh" không?

**Gap (kiểm tra tháng 12/2026):** các bài phân tích cơ chế ghép từ đều làm trên tiếng Anh hoặc vài ngôn ngữ khác, và chỉ xét ghép **bên trong một từ**. Chưa bài nào xét ghép âm tiết tiếng Việt vượt dấu cách. Mảng này chạy rất nhanh, nên cửa sổ có thể chỉ còn khoảng 6–12 tháng.

Trọng tâm đóng góp: tầng **âm tiết → từ** (vượt dấu cách), kèm góc ngôn ngữ học. Tầng **token → âm tiết** chỉ là phân tích phụ.

**Ưu tiên:** đề tài này chạy ở **nhịp thấp** cho tới khi đề tài chính (ProxyPrune-ASR) có baseline. Đừng đề xuất việc lấn sang thời gian của đề tài chính.

**Triết lý của người dùng (bắt buộc tôn trọng):** làm tới nơi, không dựa vào may mắn, **tuyệt đối không bịa hay làm đẹp số liệu**.

## 2. Câu hỏi nghiên cứu (đã chốt – giữ cả bốn trong bài đầu tiên)

RQ1 và RQ2 là lõi, làm trước. Mục tiêu nơi đăng: mức Findings (ACL/EMNLP) hoặc workshop BlackboxNLP.

- **RQ1 (có hay không):** LLM có dựng biểu diễn cấp từ cho từ đa âm tiết tiếng Việt tại âm tiết cuối không, dù giữa các âm tiết có dấu cách?
- **RQ2 (ở đâu, bằng gì):** việc ghép diễn ra ở lớp nào, do attention head hay MLP đảm nhận? Cơ chế có giống ghép subword trong một từ tiếng Anh không?
- **RQ3 (hai tầng):** tầng token → âm tiết (dấu thanh làm vỡ âm tiết thành nhiều token) có hoàn thành trước tầng âm tiết → từ không? So sánh mô hình dùng tokenizer thiên tiếng Anh với mô hình dùng tokenizer tiếng Việt.
- **RQ4 (ngôn ngữ học):** loại từ nào được ghép, loại nào không? Xét các nhóm: từ ghép đẳng lập, từ ghép chính phụ, từ láy, từ Hán Việt, từ đã từ vựng hóa so với từ có nghĩa minh bạch. Đơn vị bên trong mô hình khớp với chuẩn VLSP, UD, hay với đơn vị lớn hơn như bài AAAI 2025 lập luận?

Muốn đổi RQ thì **phải hỏi người dùng trước** và ghi vào `DECISIONS.md`.

## 3. Lộ trình và giai đoạn hiện tại

- **Giai đoạn 0 (từ nay tới Tết, hiện tại):** đọc bốn bài chính, học logit lens, Patchscopes, activation patching; ôn toán (vector, cosine, phép chiếu, hồi quy logistic). Có thể làm notebook học tập nhỏ.
- **Giai đoạn 1 (sau Tết, khoảng 2–3 tuần), thí nghiệm khả thi:**
  1. **Tái hiện kết quả tiếng Anh của Kaplan et al.** trên Qwen2.5-0.5B để kiểm tra công cụ. Bắt buộc làm trước mọi thí nghiệm tiếng Việt.
  2. Lấy vài trăm từ hai âm tiết từ UD Vietnamese-VTB. Dùng Patchscopes xem âm tiết cuối có giải mã ra cả từ không. Đối chứng bằng cặp âm tiết không tạo thành từ.
  3. **Quyết định đi tiếp hay dừng.** Ngưỡng quyết định do người dùng đặt; Claude không tự đặt và không tự tuyên bố "đi tiếp".
- **Giai đoạn 2:** RQ1 và RQ2 trên VLSP 2013; activation patching; ablation head.
- **Giai đoạn 3:** RQ3 và RQ4 trên mô hình lớn hơn (server); xây danh sách từ theo loại; viết bài.

## 4. Phần cứng và môi trường

- Laptop **Windows**, GPU **RTX 2050, 4 GB VRAM**. Sau này có thể có server.
- Lệnh phải chạy được trên PowerShell. Dùng `pathlib`.
- Khả năng chạy trên 4 GB:

| Mô hình | Trên 4 GB |
|---|---|
| Qwen2.5-0.5B | thoải mái, dùng cho giai đoạn 1 |
| Qwen2.5-1.5B, Qwen3.5-0.8B | sát giới hạn, chỉ chạy câu ngắn |
| Qwen3.5-2B, 4B | cần server |
| Mô hình có tokenizer tiếng Việt (ví dụ VinaLLaMA 7B) | cần server |

- **Không khẳng định một mô hình chạy được khi chưa chạy thử.** Nói ước tính VRAM trước khi tải mô hình lớn.

## 5. Thư viện và lỗi đã biết

- **nnterp** (lớp chuẩn hóa trên NNsight): ưu tiên dùng cho thí nghiệm, vì có sẵn logit lens và Patchscope, và giữ nguyên hành vi mô hình Hugging Face.
- **TransformerLens:** dùng để học khái niệm. Vì viết lại kiến trúc nên có thể lệch số nhỏ so với mô hình gốc; không dùng cho số liệu chính khi chưa đối chiếu.
- **Lỗi âm thầm đã biết:** từ transformers 4.54, các lớp của Qwen và Llama trả về **tensor thay vì tuple**. Phải:
  - cố định phiên bản thư viện;
  - kiểm tra kiểu đầu ra của layer bằng assert;
  - chạy bộ kiểm thử của nnterp.
- Ghi mọi phiên bản vào `requirements.txt` hoặc lock file.

## 6. Kỹ thuật (kế thừa, không tự phát minh lại)

| Kỹ thuật | Trả lời | Nguồn |
|---|---|---|
| Patchscopes: đưa trạng thái ẩn vào câu nhắc dạng "Repeat the following word" rồi xem mô hình sinh gì | RQ1, RQ3 | Kaplan; Gren; Mehta |
| Probe tuyến tính: phân biệt âm tiết giữa từ với âm tiết cuối từ | RQ1, RQ4 | Kaplan; Busigin & Pinter |
| Activation patching, đo mức khớp với biểu diễn chuẩn | RQ2 | Busigin & Pinter |
| Ablation attention head, so với ablation ngẫu nhiên | RQ2 | Gren et al. |

Lưu ý riêng cho tiếng Việt:
- Chuẩn hóa **Unicode NFC** trước khi tokenize, vì dấu thanh có hai dạng tổ hợp và mỗi dạng cho chuỗi token khác nhau.
- Với mỗi mô hình, ghi lại cách mỗi âm tiết bị tách token (số token mỗi âm tiết) trước khi phân tích.
- Câu nhắc Patchscopes: thử cả bản tiếng Anh lẫn bản tiếng Việt, và báo cáo cả hai.
- Xác định "từ" theo **nhiều chuẩn** (VLSP, UD, NIIVTB) và báo cáo mức khớp với từng chuẩn. Không ngầm chọn một chuẩn.

## 7. Dữ liệu

| Bộ | Quy mô | Truy cập / license | Vai trò |
|---|---|---|---|
| UD Vietnamese-VTB | 3.000 câu, 43.754 token | CC BY-SA 4.0, tải trực tiếp | Thí nghiệm khả thi |
| VLSP 2013 WordSeg | 75.389 câu train, 2.120 câu test | Xin qua VLSP, **không commit, không phát tán** | Chuẩn tách từ chính cho RQ1, RQ4 |
| NIIVTB | 20.588 câu | Một phần cần văn bản gốc từ VLSP | Chuẩn thứ hai để đối chiếu |
| UD Vietnamese-TueCL | Văn nói (phụ đề, bài nói) | CC BY-SA 4.0 | Đối chứng văn nói |

Cần tự xây danh sách từ theo loại cho RQ4 (vài trăm từ gán nhãn cẩn thận). **Nhãn do người dùng quyết định.** Claude chỉ được đề xuất nhãn, phải đánh dấu là "đề xuất, chưa duyệt".

`data/` phải nằm trong `.gitignore`.

## 8. Quy tắc thí nghiệm (không ngoại lệ)

- Mỗi thí nghiệm luôn có **đối chứng**: cặp âm tiết không tạo thành từ, ablation head ngẫu nhiên, probe trên nhãn xáo trộn.
- Báo cáo **khoảng tin cậy bootstrap**. Không chọn ví dụ đẹp để minh họa mà không kèm số liệu tổng.
- Không kết luận nhân quả khi chỉ có tương quan (probe đạt độ chính xác cao chưa có nghĩa là mô hình dùng thông tin đó).
- **Không bao giờ viết con số chưa chạy ra.** Chưa có thì nói "chưa chạy".
- Mỗi run lưu config, git commit hash, seed, tên và revision của mô hình, phiên bản thư viện, kết quả JSON vào `results/<run_id>/`.
- Ghi từng run vào `EXPERIMENTS.md` (chỉ thêm, không sửa lịch sử). Ghi quyết định thiết kế vào `DECISIONS.md`.
- Kết quả xấu hay âm tính vẫn ghi lại.

## 9. Bảo mật nghiên cứu

- Repo **private**. Không push lên remote công khai, không đăng code, kết quả hay ý tưởng ra ngoài khi chưa được yêu cầu rõ. Rủi ro bị làm trước là rủi ro lớn nhất của đề tài này.
- Không gửi dữ liệu hay nội dung bản thảo tới API hay dịch vụ bên ngoài. Logging cục bộ.
- Token Hugging Face để trong biến môi trường, `.env` nằm trong `.gitignore`.

## 10. Cấu trúc repo đề xuất

```
configs/
data/              # (gitignored)
src/
  text_norm.py     # NFC + test
  tokenization.py  # thống kê token/âm tiết theo mô hình
  datasets/        # đọc UD/VLSP, sinh cặp từ và cặp đối chứng
  patchscopes.py
  probes.py
  patching.py
  ablation.py
notebooks/         # học tập + phân tích
results/
EXPERIMENTS.md
DECISIONS.md
```

## 11. Cách làm việc với người dùng

- Người dùng mới với interpretability và còn hổng toán. Giải thích khái niệm bằng ví dụ tiếng Việt cụ thể, ngắn gọn, trước khi viết code.
- Bước nhỏ, chạy được ngay, mỗi bước có cách kiểm tra.
- Không chắc thì hỏi. Thấy kết quả bất thường thì báo ngay.
- Không tự sửa tài liệu nghiên cứu của người dùng khi chưa bàn trước.

## 12. Tài liệu cốt lõi

- Inside the LLM Word Factory (Busigin & Pinter, Findings EMNLP 2026): aclanthology.org/2026.findings-emnlp.1654
- Specialized Attention Heads in Early Word Reconstruction (Gren, Östling, Kurfalı, BlackboxNLP 2026): aclanthology.org/2026.blackboxnlp-1.11
- Defragmenting Language Models (Mehta et al., COLM 2026, có tiếng Việt): arXiv 2604.16656
- From Tokens to Words (Kaplan et al., ICLR 2025): arXiv 2410.05864
- Token Erasure (Feucht et al., 2024): arXiv 2406.20086
- Vocab Diet (Findings ACL 2026): aclanthology.org/2026.findings-acl.1618
- Vietnamese Words Are Not Constructed from Syllables (AAAI 2025, UIT)
- The Tokenization Tax (NeurIPS 2026)
- Word Recovery in LLMs: arXiv 2603.10771
- Beyond Atomic Tokens: Factorizing Syllables: arXiv 2609.21362
- SuperBPE: arXiv 2503.13423
- nnterp: arXiv 2511.14465
