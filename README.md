# SpaceWord

Nghiên cứu xem LLM có ghép các âm tiết tiếng Việt cách nhau bởi dấu cách thành biểu diễn cấp từ hay không. Bối cảnh và quy tắc xem `CLAUDE_SpaceWord.md`. Quyết định thiết kế xem `DECISIONS.md`. Tóm tắt các phương pháp kế thừa xem `documents/research_notes.md`.

## Cài đặt (PowerShell)

```powershell
.\env\Scripts\Activate.ps1
# 1) torch có CUDA, cài từ index của PyTorch (chọn bản CUDA hợp với driver)
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu128
# 2) các thư viện còn lại, đã ghim phiên bản
pip install -r requirements.txt
# 3) package của repo
pip install -e . --no-deps
python -m pytest            # unit test, không cần GPU hay dữ liệu
```

## Pipeline (Giai đoạn 1)

| Bước | Lệnh | Cần |
|---|---|---|
| 0. Kiểm tra môi trường và mô hình | `python scripts/check_env.py --model Qwen/Qwen2.5-0.5B` | GPU; in ước tính VRAM trước khi tải |
| 1. Tải UD (bản ghim r2.19) | `python scripts/download_ud.py vi_vtb vi_tuecl en_pud` | mạng |
| 2. Sinh item | `python scripts/build_items.py configs/items_vi_vtb.yaml` | chỉ dữ liệu (bản tiếng Anh cần thêm tokenizer) |
| 3. Thống kê token mỗi âm tiết | `python scripts/tokenization_report.py data/processed/vi_vtb_2syl/items.jsonl --tokenizers Qwen/Qwen2.5-0.5B` | chỉ tokenizer |
| 4. Trích trạng thái ẩn | `python scripts/extract_states.py data/processed/vi_vtb_2syl/items.jsonl configs/run_qwen25_05b.yaml` | mô hình; tự chạy sanity check trước |
| 5. Patchscopes | `python scripts/run_patchscopes.py results/<extract_run_id>` | mô hình |
| 6. Probe | `python scripts/run_probe.py results/<extract_run_id>` | CPU |

Theo CLAUDE.md, bước kiểm tra công cụ tiếng Anh phải chạy **trước** mọi thí nghiệm tiếng Việt. Thứ tự: bước 2 với `configs/items_en_pud.yaml`, rồi bước 4–6.

Mỗi run ghi vào `results/<run_id>/`: `config.json`, `provenance.json` (git commit, seed, commit của mô hình, phiên bản thư viện, GPU) và kết quả JSON. Sau mỗi run, ghi thêm một mục vào `EXPERIMENTS.md`.

## Cấu trúc

```
configs/                  datasets.yaml, items_*.yaml, run_*.yaml
src/spaceword/
  text_norm.py            NFC, tách âm tiết, dấu thanh, lọc âm tiết tiếng Việt
  tokenization.py         ánh xạ âm tiết sang token (offset mapping), thống kê RQ3
  datasets/conllu.py      đọc CoNLL-U (FORM có dấu cách)
  datasets/items.py       từ đích, đối chứng cross_boundary, các view đầu vào
  datasets/nonwords.py    phi từ theo Kaplan et al.
  modeling.py             nạp nnterp, sanity check so với HF, trích trạng thái ẩn
  patchscopes.py          vá và giải mã greedy, chấm truy hồi
  probes.py               k-NN và logistic theo lớp, có đối chứng nhãn xáo trộn
  stats.py                bootstrap theo câu (cluster)
  runlog.py               run_id, provenance
scripts/                  các bước của pipeline
tests/                    unit test (dùng tokenizer giả, không cần mô hình)
```

Chưa làm (Giai đoạn 2): activation patching theo thành phần, ablation head (sẽ cần `attn_implementation="eager"`).
