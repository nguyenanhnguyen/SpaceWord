# Ghi chú research cho Giai đoạn 1 (19/12/2026)

Mục đích: ghi lại **chính xác** các phương pháp đã đọc, để code kế thừa đúng và không tự phát minh lại.
Mỗi mục ghi rõ đã đọc tới đâu. Mục nào chỉ đọc qua tóm tắt thì đánh dấu *(chưa kiểm chứng nguyên văn)*.

---

## 1. Kaplan et al., *From Tokens to Words* (ICLR 2025), arXiv 2410.05864

Đã đọc: bản HTML v4, từ Mục 3 tới Mục 6 (nguyên văn). Phụ lục chỉ đọc qua tóm tắt. Code: github.com/schwartz-lab-NLP/Tokens2Words, đọc `run_patchscopes.py` và `word_retriever.py`.

**Probe từ / phi từ (Mục 3)**
- Dữ liệu là 10.000 từ lấy từ Gutenberg, tách theo tokenizer Llama2: 53% từ có 2 token, 37,3% có 3 token, phần còn lại có 4 token.
- Phi từ (nonword) được sinh bằng cách xáo các token, giữ phân bố theo vị trí: mảnh đầu lấy từ kho mảnh đầu, mảnh cuối lấy từ kho mảnh cuối, ví dụ "ing" vẫn đứng cuối. Bộ ARC Nonword cho kết quả tương tự.
- Probe là k-NN với k = 4, khoảng cách Euclid, đặt trên trạng thái ẩn của **token cuối**. Chia 80/20.
- Kết quả trên Llama2-7B: tách được từ lớp 2–6, đỉnh 89% ở lớp 13, giảm sau lớp 20. Token áp chót chỉ đạt 61%.

**Patchscopes (Mục 4.2)**
- Câu nhắc trong bài: `"Repeat this word twice: 1) X 2)"`, mỗi từ kèm 100 token ngữ cảnh.
- Kết quả trên Llama2-7B: lấy vector ở lớp 5–7 thì 64% từ được lặp lại đúng, đỉnh ở lớp 7. 77,4% từ được giải mã đúng ở ít nhất một lớp, 22,6% không bao giờ.
- **Bài báo không nói** vector được vá vào lớp nào của lần chạy đích, sinh bao nhiêu token, hay tiêu chí khớp là gì.
- **Code thì cho biết:** vector được ghi đè lên **embedding đầu vào** (`inputs_embeds`) tại mọi vị trí X. Câu nhắc mặc định là `"X, X, X, X,"`. Giải mã greedy, 20 token. Không tìm thấy hàm chấm điểm trong các file đã đọc.

**Từ bị tách nhân tạo và lỗi chính tả (Mục 4.1)**
- Tách từ một token dài hơn 3 ký tự thành 2–5 mảnh. Lỗi chính tả gồm đảo hai ký tự liền kề, xoá một ký tự, hoặc chèn một ký tự.
- Đọc ra bằng logit lens chiếu lên **ma trận embedding đầu vào**, không phải unembedding.

**FFN và attention (Mục 5)**
- FFN: áp logit lens lên đầu ra FFN. Ablation khoảng 5% FFN có chủ đích làm tỷ lệ truy hồi rơi từ 85% xuống 18%, có đối chứng ablation ngẫu nhiên.
- Attention: trọng số attention từ token cuối tới token tiền tố cao ở lớp 2–3.

**Mô hình đã dùng:** Llama2-7B, Llama3-8B, Mistral-7B, Yi-6B. **Không có Qwen, không có mô hình dưới 1B.**

---

## 2. Gren, Östling, Kurfalı, *Specialized Attention Heads in Early Word Reconstruction* (BlackboxNLP 2026)

Đã đọc: toàn văn PDF.

- **Dữ liệu:** UD-PUD v2.17 (tiếng Anh, Thổ Nhĩ Kỳ, Trung). Mỗi ngôn ngữ 250 từ duy nhất kèm ngữ cảnh bên trái. Loại PUNCT, PROPN, SYM, NUM. Loại từ ở 3 vị trí đầu câu. Tối đa 2 từ mỗi câu.
- **Patchscopes:** câu nhắc `"Repeat the following word: X, X, X,"`. Sinh **10 token greedy**. Thành công nếu **từ gốc xuất hiện trong chuỗi sinh ra**. Truy hồi tích luỹ tính tới lớp l, **không tính lớp embedding**. Bản tiếng Trung và Thổ Nhĩ Kỳ do người bản ngữ dịch. Bài cũng **không nói** vá vào lớp nào của lần chạy đích.
- **Chọn head:** S = z(Δattn) + z(Δnorm). So attention trong biên từ (token cuối → token áp chót) với attention qua biên từ (token đầu → token cuối của từ trước). Chuẩn L2 lấy trước phép chiếu đầu ra. Chỉ xét 15 lớp đầu.
- **Ablation:** zero-ablation 1/3/5% số head. Đối chứng là ablation ngẫu nhiên cùng số head, cùng lớp, trừ các head đã chọn.
- **Thống kê:** 10.000 lần bootstrap theo câu. Kiểm định hoán vị cặp theo câu.
- **Số đã công bố cho Qwen2.5, tiếng Anh, truy hồi tích luỹ ở lớp cuối (Bảng 3):**

  | Mô hình | Truy hồi tích luỹ (lớp cuối) |
  |---|---|
  | Qwen2.5-0.5B | **0,12** |
  | Qwen2.5-1.5B | 0,74 |
  | Qwen2.5-3B | 0,67 |
  | Qwen2.5-7B | 0,81 |

  Theo bài, mô hình nhỏ (0.5B, 1.5B) rải đều việc truy hồi qua các lớp, còn 3B và 7B có đỉnh sớm.

**Hệ quả cho đề tài:**
1. Đây là bài **duy nhất** đã chạy đúng giao thức này trên Qwen2.5-0.5B. Vì vậy với 0.5B, kiểm tra công cụ nên đối chiếu số của Gren, vì Kaplan không có số cho Qwen.
2. Với 0.5B, Patchscopes chỉ đọc ra được 12% từ tiếng Anh. Kết quả âm tính trên tiếng Việt ở 0.5B sẽ khó diễn giải: không biết là mô hình không ghép, hay chỉ là phép đọc quá yếu. Xem DECISIONS.md, mục D9.
3. Bài **chưa** xét tiếng Việt, cũng **chưa** xét đơn vị vượt dấu cách. Gap của đề tài vẫn còn so với bài này.

---

## 3. Busigin & Pinter, *Inside the LLM Word Factory* (Findings EMNLP 2026), arXiv 2606.08562

Đã đọc: bản arXiv v2, khoảng nửa đầu nguyên văn. Phần còn lại và phụ lục chỉ qua tóm tắt *(chưa kiểm chứng nguyên văn)*. Code: github.com/MeLeLBGU/Word-Factory (chưa đọc).

- **Canonicity:** cosine giữa `resid_post` tại token cuối của từ bị tách nhân tạo và `resid_post` của phiên bản một token của chính từ đó, cùng vị trí, ở lớp n−2.
- **Activation patching:** vá một thành phần từ cặp thành công sang cặp thất bại. Đo phần khoảng cách canonicity được đóng lại.
  - Llama2-7B: attn_out ở lớp 1 đóng được 53% (với LST). MLP đạt đỉnh ở lớp 2, đóng 28%.
  - 80% khoảng cách được đóng ở lớp 2 với từ 2 token.
- **Probe:** hướng hiệu trung bình, AUROC, CV nhóm theo từ. Nhãn xáo trộn cho 0,49–0,52.
- **Giới hạn quan trọng:** phương pháp **cần một biểu diễn chuẩn** (từ một token). Từ đa âm tiết tiếng Việt **không có** phiên bản một token trong Qwen. Muốn dùng canonicity cho RQ2 thì phải tự định nghĩa lại "biểu diễn chuẩn". Đây là câu hỏi thiết kế mở, xem D13.
- Chỉ làm trên tiếng Anh. Có 12 mô hình, không có Qwen.

---

## 4. Mehta et al., *Defragmenting Language Models* (arXiv 2604.16656)

Mới đọc tóm tắt. Bài mô tả hiện tượng "subword detokenization" diễn ra dần qua các lớp, và đề xuất FragMend để mở rộng từ vựng. **Chưa đọc phần tiếng Việt.** Cần đọc trước khi viết phần related work.

## 5. Các bài chưa đọc trong lần này

AAAI 2025 (UIT), Token Erasure, Vocab Diet, Tokenization Tax, Word Recovery, Beyond Atomic Tokens, SuperBPE.

**Gap chưa được kiểm tra lại.** Lý do: kiểm tra gap phải tìm kiếm bằng cụm từ mô tả đúng ý tưởng của đề tài, mà CLAUDE.md mục 9 yêu cầu không đưa ý tưởng ra ngoài. Bạn nên tự kiểm tra trên Google Scholar hoặc arXiv.

---

## 6. Thư viện (đã đọc mã nguồn, không chỉ docs)

- **nnterp 2.0.0:** bản mới nhất trên PyPI ngày 19/12/2026. Cần nnsight ≥ 0.8, transformers ≥ 5.19, Python ≥ 3.10.
  - `patchscope_lens`, `logit_lens`, `TargetPrompt`, `repeat_prompt` đã **bị bỏ** ở bản 2.x. Logit lens nay là `model.project_on_vocab(h)`.
  - Phần trong CLAUDE.md mục 5 ("có sẵn logit lens và Patchscope") đã **lỗi thời**.
  - `model.layers[i].layer_output` luôn là tensor `[batch, seq, hidden]`, kể cả khi block HF trả về tuple. Họ Qwen2 bao luôn Qwen2.5, theo docstring của `nnterp/families/qwen2.py`.
  - Bộ test của nnterp chạy theo từng họ mô hình, mỗi họ dùng checkpoint tí hon cố định: `python -m pytest tests/families/test_qwen2.py`. **Không có** lệnh `run_tests --model-names` như docs cũ.
- **nnsight 0.8.4:**
  - `model.trace(...)` nhận danh sách id token có độ dài khác nhau, tự **đệm bên trái** và thêm `position_ids` lấy từ mask.
  - Giá trị đã `.save()` là tensor thường sau khối `with`.
  - Có `tracer.stop()`.
- **Kiểm tra im lặng:** `spaceword.modeling.sanity_check` so từng lớp của nnterp với `output_hidden_states` của HF trong **cùng một lượt chạy**, và so logit lens của lớp cuối với logits. Hàm này chạy tự động ở đầu mỗi lần trích xuất.

## 7. Dữ liệu UD

- UD Vietnamese-VTB và TueCL: từ đa âm tiết là **một token**, cột FORM chứa **dấu cách thật**, ví dụ `bắt chuyện`, không dùng `_`.
  - Dòng `# text =` của VTB không có dấu cách sau `=`.
  - Không thấy dòng phạm vi (`1-2`) hay nút rỗng (`1.1`) trong phần đã xem. Bộ đọc vẫn xử lý được nếu có.
- UD release mới nhất là **r2.19**, đã kiểm tra tag tồn tại trên cả 4 repo. Ghim trong `configs/datasets.yaml`.
- Theo trang UD, VTB có 3.323 câu và 58.069 token. Con số này **khác** với 3.000 câu và 43.754 token ghi trong CLAUDE.md mục 7, có thể do khác bản phát hành. **Chưa tải về để đếm.** `summary.json` sẽ ghi số thật.
