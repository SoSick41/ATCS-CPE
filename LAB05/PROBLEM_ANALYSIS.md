# ปัญหาและการแก้ไขปัญหาของ RAG System

เอกสารนี้วิเคราะห์ปัญหาที่พบจริงและปัญหาที่อาจเกิดขึ้นในระบบ RAG
(**Smartphone Care Question Answering System**) ที่พัฒนาขึ้นใน `LAB03` โดยไล่ตามลำดับ
การทำงานของ pipeline จริงในโค้ด พร้อมอธิบายสาเหตุ วิธีตรวจสอบ (รันจริงกับข้อมูลจริง
ในโปรเจกต์ ไม่ใช่การเดา) และแนวทางแก้ไข ให้สอดคล้องกับ source code ที่ใช้งานอยู่

---

## 1. ภาพรวมสถาปัตยกรรมและลำดับการทำงาน

ระบบแบ่งเป็น 2 เฟส

**เฟสสร้างดัชนี — `build_index.py`**

```
data/Phone_qa.txt
  → document_loader.load_qa_file()      แปลงไฟล์ Q&A เป็น records
  → text_splitter.build_chunks()        รวม "Question: … Answer: …" แล้วตัดเป็น chunk
  → embedding_model.EmbeddingModel()    encode เป็นเวกเตอร์ (normalize)
  → vector_store.VectorStore.build()    สร้าง FAISS IndexFlatIP  → document.index
  → hybrid_retriever.build_bm25()       สร้าง BM25 index         → bm25_index.pkl
  → index_meta.save()                   บันทึกลายเซ็นของ dataset  → index_meta.json
```

**เฟสตอบคำถาม — `main.py` → `rag_pipeline.RAGPipeline.ask()`**

```
User Query
  → query_transform.QueryTransformer.transform()   ปรับ/ขยายคำถาม   (USE_QUERY_TRANSFORM)
  → hybrid_retriever.HybridRetriever.retrieve()     BM25 + dense + RRF (USE_HYBRID)
  → rerankers.Reranker.rerank()                     จัดอันดับใหม่     (USE_RERANK)
  → generator.Generator.generate()                  LLM เขียนคำตอบ + อ้างอิง [n] (USE_LLM)
  → memory.ConversationMemory                       เก็บบทสนทนา       (USE_MEMORY)
```

การประเมินผลอยู่ในโฟลเดอร์ `evaluation/` ใช้ `data/golden_set.json` เป็นเฉลย
(สร้างจาก `vector_db/chunk_store.json` ปัจจุบันด้วย `build_golden_set.py`)

---

## 2. ตารางสรุปปัญหา

| # | ขั้นตอน | ปัญหา | ความรุนแรง | สถานะ |
|---|---------|-------|-----------|-------|
| P1 | Generation (โหมดไม่ใช้ LLM) | `NoLLM` แยกข้อความด้วย marker ภาษาอังกฤษที่ไม่มีอยู่ใน prompt จริง | สูง | ยังไม่แก้ |
| P2 | Config / CLI | `config.SHOW_SOURCES` ตั้งค่าแล้วไม่มีผล เพราะโค้ดแสดงผลถูกคอมเมนต์ทิ้งใน `main.py` | สูง | ยังไม่แก้ |
| P3 | Index versioning | ไม่มี `index_meta.json` → ตัวเตือน index ล้าสมัยไม่ทำงาน | กลาง | ยังไม่แก้ |
| P4 | Chunking | `split_text()` ตัดกลางคำภาษาไทย + `format_context()` จะซ้ำคำตอบเต็มถ้า chunk ถูกแยกหลาย part | ต่ำ (ตอนนี้ยังไม่กระทบ) | เป็นความเสี่ยง |
| P5 | Query Transform | `SLANG_MAP` ใช้ `str.replace()` ตรง ๆ เสี่ยงแทนคำซ้อนกัน + ฟีเจอร์ปิด default | กลาง | ยังไม่แก้ |
| P6 | Reranking / Query Transform | `USE_RERANK`, `USE_QUERY_TRANSFORM` ปิดโดย default, โหลดโมเดลพลาดแล้ว fallback เงียบ | กลาง | ยังไม่แก้ |
| P7 | Data quality | `document_loader.load_qa_file()` ทิ้งบรรทัดคำตอบต่อเนื่องแบบเงียบ ๆ | ต่ำ (แฝง) | ยังไม่แก้ |
| P8 | Indexing / Retrieval | ไม่มีการตรวจว่า FAISS / chunk_store / BM25 มีจำนวนตรงกันตอนโหลด | กลาง | ป้องกันบางส่วน |
| P9 | Memory | `is_followup()` ตรวจคำถามต่อเนื่องหลุดง่าย (ใช้ prefix-matching คำจำกัด) | ต่ำ | ยังไม่แก้ |
| P10 | Retrieval | ไม่มีเกณฑ์คะแนนขั้นต่ำ คำถามนอกคลังก็ได้ context เสมอ | กลาง | ยังไม่แก้ |
| P11 | Generation | fallback เมื่อ LLM ล่มกลางคัน คืนคำตอบดิบเงียบ ๆ (debug log ถูกคอมเมนต์ไว้) | ต่ำ-กลาง | ยังไม่แก้ |
| P12 | Evaluation | `eval_retrieval.py` แก้ `config.USE_HYBRID` ระดับ global โดยไม่มี `try/finally` | ต่ำ | ยังไม่แก้ |
| P13 | Evaluation (คุณภาพชุดทดสอบ) | golden set มี variant `slang` ครอบคลุมแค่ 20/60 ข้อ (33%) เพราะ `TO_SLANG` มีแค่ 6 คำ | ต่ำ-กลาง | ยังไม่แก้ |
| P14 | Environment | ไม่มี `requirements.txt` / `README.md` ในชุดที่ส่งมา, ต้องพึ่ง Ollama local โดย default | กลาง | ยังไม่แก้ |
| P15 | Environment (I/O) | `UnicodeEncodeError` ตอน print ภาษาไทยบน Windows | — | **แก้แล้ว** |
| — | Code hygiene | คอมเมนต์/ตัวอย่างในหลายไฟล์ยังเป็นโดเมนเดิม "สุขภาพทางเพศ" (condom, PrEP/PEP) ทั้งที่ dataset เปลี่ยนเป็นมือถือแล้ว — **แต่ golden_set/chunk_store ตรวจแล้วสอดคล้องกันดี ไม่ใช่บั๊กเชิงข้อมูลแบบ P1 ในเคสรถยนต์** | ต่ำ | เป็น cosmetic |
| — | Code hygiene | `src/retriever.py` (dense-only) เป็นโค้ด lab เดิมที่ไม่ถูกเรียกใช้จริงใน `rag_pipeline.py` (dead code) | ต่ำ | ยังไม่ลบ |

---

## 3. วิเคราะห์รายขั้นตอน

### 3.1 การโหลดเอกสาร (`src/document_loader.py`)

**P7 — บรรทัดที่ผิดรูปแบบถูกข้ามเงียบ ๆ**

`load_qa_file()` (บรรทัด 25-45) วนอ่านทีละบรรทัด รับเฉพาะบรรทัดที่ขึ้นต้นด้วย `[หมวด`,
`Q:` หรือ `A:` เท่านั้น ถ้าคำตอบยาวเกิน 1 บรรทัดในไฟล์ต้นฉบับ (บรรทัดต่อไม่มี `Q:`/`A:`
นำหน้า) บรรทัดนั้นจะไม่เข้าเงื่อนไข if/elif ไหนเลย → **ถูกทิ้งไปโดยไม่มีการแจ้งเตือน**

- **สาเหตุ:** parser จับเฉพาะ prefix ตายตัว และไม่มีการนับ/ยืนยันจำนวน record ที่ควรได้
- **สภาพจริงตอนนี้ (ตรวจแล้ว):** `data/Phone_qa.txt` เป็นรูปแบบ Q/A บรรทัดเดียวล้วน
  (`Q: ... \n A: ... \n\n`) จึงยังไม่ชนบั๊กนี้ในข้อมูลชุดปัจจุบัน — **ยังไม่กระทบผลลัพธ์
  แต่เป็นความเสี่ยงแฝง** ถ้าใครแก้ dataset ให้คำตอบยาวหลายบรรทัดในอนาคต
- **วิธีตรวจสอบ:**
  ```
  python -c "from src.document_loader import load_qa_file; import config; print(len(load_qa_file(config.SOURCE_FILE)))"
  ```
  ผลจริงที่รันได้: `300` records จาก 927 บรรทัดในไฟล์ (ตรงกับจำนวน chunk ใน `vector_db/chunk_store.json`
  ที่มี 300 รายการพอดี → ยืนยันว่าตอนนี้ parser ไม่ทิ้งข้อมูลไปจริง)
- **แนวทางแก้ไข:**
  - ให้ `load_qa_file()` เก็บ list ของบรรทัดที่ไม่เข้าเงื่อนไขไว้ แล้ว `print` สรุปตอนจบ
  - รองรับคำตอบหลายบรรทัด: สะสมบรรทัดต่อเนื่องเข้ากับ `A:` ปัจจุบันจนกว่าจะเจอ `Q:`/`[หมวด`/บรรทัดว่างถัดไป

---

### 3.2 การแบ่งชิ้นข้อความ / Chunking (`src/text_splitter.py`, `src/prompt_templates.py`)

**P4 — `split_text()` ตัดตามจำนวนตัวอักษรดิบ**

```python
chunks.append(text[start:start + chunk_size])
```

- **ปัญหา:**
  1. ตัดกลางคำ/กลางพยางค์ภาษาไทย ทำให้ embedding ของ chunk ท่อนหลังมีเศษคำที่ไม่มีความหมาย
  2. `format_context()` ใน `prompt_templates.py` บรรทัด 39 ใช้ `chunk.get('answer')`
     (คำตอบเต็มของ record) ไม่ใช่ `chunk['text']` (ชิ้นที่ถูกตัดจริง) — ถ้าคำตอบหนึ่งถูกตัด
     เป็นหลาย chunk แล้วถูก retrieve มาพร้อมกันหลายชิ้น context ที่ส่งให้ LLM จะมี
     **คำตอบเต็มซ้ำกันหลายรอบ** ภายใต้เลขอ้างอิง `[n]` คนละหมายเลข — เปลืองพื้นที่ prompt
     และ LLM อาจอ้าง citation ผิดชิ้น
- **สาเหตุ:** ตัดแบบ fixed-size character window ไม่สนขอบเขตประโยค
- **สภาพจริงตอนนี้ (ตรวจแล้ว):**
  ```
  python -c "import json;d=json.load(open('vector_db/chunk_store.json',encoding='utf-8'));print(len(d), max(c['part_idx'] for c in d))"
  ```
  ผลจริง: `300 0` — จำนวน chunk เท่ากับจำนวน record (300=300) และ `part_idx` สูงสุด = `0`
  แปลว่า **ยังไม่มีคำตอบข้อไหนถูกแบ่งเลย** เพราะคำตอบส่วนใหญ่สั้นกว่า `CHUNK_SIZE = 400`
  ตัวอักษร จึง **ยังไม่กระทบผลลัพธ์ปัจจุบัน** แต่เป็นระเบิดเวลาเมื่อมีการเพิ่มคำตอบยาว ๆ
  (เช่นหมวด "ปัญหาฮาร์ดแวร์และการซ่อมบำรุงขั้นสูง" ที่มักตอบยาว)
- **แนวทางแก้ไข:**
  - ตัดตามขอบเขตประโยค (เช่น `pythainlp.tokenize.sent_tokenize`) แล้วค่อยรวมให้ได้ขนาด
    ใกล้ `CHUNK_SIZE`
  - แก้ `format_context()` ให้ dedupe ตาม `qa_id` ก่อนใส่ลง prompt กันคำตอบซ้ำ

---

### 3.3 การสร้าง Embedding (`src/embedding_model.py`)

**ปัญหาที่อาจเกิด: มิติเวกเตอร์ไม่ตรงกับ index เดิมหลังเปลี่ยนโมเดล**

ถ้าแก้ `EMBEDDING_MODEL_NAME` แล้วไม่ได้ build ใหม่ เวกเตอร์คำถาม (มิติใหม่) จะถูกส่งเข้า
FAISS index (มิติเดิม) → FAISS โยน assertion error

- **วิธีตรวจสอบ/ป้องกัน:** `EMBEDDING_MODEL_NAME` อยู่ใน `index_meta.TRACKED_SETTINGS` อยู่แล้ว
  ระบบจะเตือนผ่าน `warn_if_stale()` — แต่จะเตือนได้ต่อเมื่อมีไฟล์ `index_meta.json`
  (ดู **P3** ด้านล่าง ซึ่งตอนนี้ไฟล์นี้หายไปจริง)
- **ตรวจยืนยันมิติจริง:** `document.index` ที่แนบมามีมิติ `384` ตรงกับโมเดล
  `paraphrase-multilingual-MiniLM-L12-v2` (384 มิติ) ในปัจจุบัน — ยังไม่มีปัญหาจริง
  ตอนนี้ แต่ไม่มีเกราะป้องกันหากมีคนแก้โมเดลแล้วลืม rebuild

---

### 3.4 การสร้าง Vector Index และ BM25 Index (`src/vector_store.py`, `src/hybrid_retriever.py`, `build_index.py`)

**P8 — ไม่มีการตรวจความสอดคล้องของดัชนี 3 ชุดตอนโหลด**

`HybridRetriever.retrieve()` ใช้ตำแหน่งที่ FAISS/BM25 คืนมาไป index ตรง ๆ:

```python
chunk = dict(self.chunks[position])
```

สมมติฐานคือตำแหน่งใน `document.index`, ลำดับใน `chunk_store.json`, และลำดับ corpus ของ
`bm25_index.pkl` ตรงกันแบบ 1:1 ทั้งหมด

- **ปัญหา:** `build_index.py` ตรวจแค่ `len(embeddings) != len(chunks)` **ตอน build**
  ถ้าภายหลัง build ใหม่แค่บางไฟล์ หรือ copy ไฟล์ `vector_db/` ข้ามเวอร์ชันข้อมูลกัน
  จะได้ chunk ผิดตำแหน่งแบบ **เงียบ ๆ** ไม่มี error ผลค้นจะดูเหมือนใช้ได้แต่ผิดข้อ
- **วิธีตรวจสอบ (รันจริงแล้ว):**
  ```python
  import faiss, json, pickle
  idx = faiss.read_index("vector_db/document.index")
  ch  = json.load(open("vector_db/chunk_store.json", encoding="utf-8"))
  bm  = pickle.load(open("vector_db/bm25_index.pkl", "rb"))
  print(idx.ntotal, len(ch), bm.corpus_size)
  ```
  ผลจริง: `300 300 300` — **ตอนนี้ทั้งสามไฟล์สอดคล้องกัน ยังไม่มีปัญหาเกิดขึ้นจริง**
  แต่โค้ดยังไม่มี assertion ป้องกันไว้เลย ถ้าอนาคตมีการ rebuild เพียงบางไฟล์จะพังแบบเงียบ
- **แนวทางแก้ไข:** ใน `HybridRetriever.__init__` เพิ่ม
  `assert self.store.index.ntotal == len(self.chunks)` และถ้าเปิด hybrid ให้เทียบกับ
  `self.bm25.corpus_size` ด้วย พร้อมข้อความบอกให้รัน `python build_index.py` ใหม่

**ปัญหาที่อาจเกิด: `bm25_index.pkl` เป็นไฟล์ pickle**

`save_bm25()` / `load_bm25()` ใช้ `pickle` ตรง ๆ — โหลด pickle จากแหล่งที่ไม่น่าเชื่อถือมี
ความเสี่ยงด้านความปลอดภัย และผูกกับเวอร์ชัน `rank_bm25`/Python

- **แนวทางแก้ไข:** ระบุใน README ว่าไฟล์ใน `vector_db/` เป็น artifact ที่ต้อง regenerate
  เอง ไม่ควรรับมาจากคนอื่น และควร rebuild เมื่ออัปเกรดไลบรารี

---

### 3.5 การตัดคำภาษาไทย / BM25 (`src/hybrid_retriever.py`)

**ปัญหาที่อาจเกิด: fallback ตัดคำแบบ 3-gram คุณภาพต่ำเมื่อไม่มี pythainlp**

```python
except ImportError:
    return [text[i:i + 3] for i in range(max(1, len(text) - 2))]
```

- **ตรวจแล้ว (บนสภาพแวดล้อมที่ใช้ตรวจงานนี้):** `import pythainlp` → `ModuleNotFoundError`
  แปลว่าถ้ารันในสภาพแวดล้อมที่ไม่ได้ลง `pythainlp` ระบบจะตัดคำไทยด้วย sliding-window
  3 ตัวอักษรแทน ซึ่งทำให้ BM25 จับคำผิดคำ (เช่น "แบตเตอรี่" กลายเป็น n-gram ที่ไม่ตรงกับ
  คำค้นที่พิมพ์มาแบบคำเต็ม) คุณภาพ keyword search ตกลงชัดเจน โดยเฉพาะ query แบบ `partial`
  ใน golden set (มี 50/60 ข้อ)
- **สาเหตุ:** โปรเจกต์ไม่มีไฟล์ `requirements.txt` ระบุ dependency ไว้ (ดู **P14**)
  จึงมีโอกาสสูงที่เครื่องอื่นจะรันโดยไม่มี `pythainlp`
- **แนวทางแก้ไข:** `pip install pythainlp` ให้เป็นส่วนหนึ่งของ setup ที่บังคับ (ไม่ใช่แค่
  fallback เงียบ ๆ) และพิมพ์คำเตือนชัดเจนเมื่อ fallback ทำงาน (ตอนนี้ไม่มี log แจ้งเลยว่า
  กำลังใช้วิธีสำรอง)

**SLANG_MAP / query normalize (`query_transform.py`) — P5**

`SLANG_MAP` ใน `normalize_query()` ใช้ `text.replace(slang, formal)` วนตาม dict order —
ถ้าข้อความมีทั้งคำที่แมพไปปลายทางเดียวกัน เช่น `"โทรศัพท์"` และ `"มือถือ"` (ทั้งคู่ → `"สมาร์ตโฟน"`)
คำว่า `"โทรศัพท์มือถือ"` จะกลายเป็น `"สมาร์ตโฟนสมาร์ตโฟน"` ซ้ำคำ

- **วิธีตรวจสอบ:**
  ```
  python -c "from src.query_transform import normalize_query; print(normalize_query('โทรศัพท์มือถือร้อนมาก'))"
  ```
- **แนวทางแก้ไข:** ใช้ regex word-boundary แทน `str.replace` ตรง ๆ, เรียงคีย์จากยาวไปสั้น
  ป้องกันแมพซ้อน

---

### 3.6 Reranking (`src/rerankers.py`, `config.py`) — P6

- `config.USE_RERANK = False` (ปิดโดย default) ทั้งที่โค้ด cross-encoder รองรับครบ
  (`BAAI/bge-reranker-v2-m3`) ระบบจึงพึ่ง RRF (BM25+dense) ล้วนในการจัดอันดับสุดท้าย
  ความแม่นยำต่ำกว่าที่ระบบออกแบบไว้เต็มศักยภาพ
- `get_reranker()` ดักทุก exception (บรรทัด 62-66) ถ้าโหลดโมเดลไม่สำเร็จ (แรมไม่พอ/เน็ตหลุด)
  จะคืน `None` เงียบ ๆ ระบบยังรันได้แต่ไม่ rerank โดยไม่มี log แจ้งผู้ใช้ปลายทาง
- **วิธีตรวจสอบ:** เปิด `USE_RERANK = True` แล้วรัน `python -m evaluation.eval_retrieval`
  เทียบ MRR/nDCG กับตอนปิด (สคริปต์เขียน comment ไว้เองว่า `hybrid+rerank` ควรดีกว่า
  `hybrid` บน MRR/nDCG มากกว่า Hit@10 — ยังไม่เคยถูกรันจริง เพราะ `outputs/eval_retrieval.json`
  ยังไม่มีในไฟล์ที่ส่งมา)
- **แนวทางแก้ไข:** เปิด `USE_RERANK = True` เป็นค่า default ถ้าเครื่องรองรับ และ surface
  สถานะ reranker (สำเร็จ/fallback) ผ่าน `result` ที่ pipeline คืน ไม่ใช่แค่ `print`

---

### 3.7 Generation (`src/generator.py`, `src/prompt_templates.py`) — P1, P11

**P1 — บั๊กจริง ยืนยันแล้ว: `NoLLM.chat()` แยก context ด้วย marker ที่ไม่ตรง prompt จริง**

```python
parts = user_message.split("reference data :")
context = parts[1].split("Q of user")[0].strip()
```

แต่ `USER_PROMPT` ใน `prompt_templates.py` เขียนเป็นภาษาไทยล้วน:

```python
USER_PROMPT = """{history}ข้อมูลอ้างอิง:
{context}

คำถามของผู้ใช้: {question}
..."""
```

- **สาเหตุ:** สอง marker string ในสองไฟล์เขียนไม่ตรงกัน (`generator.py` แยกด้วยคำอังกฤษ
  ที่ไม่เคยปรากฏใน prompt ไทยเลย)
- **วิธีตรวจสอบ:**
  ```
  grep -rn "reference data\|Q of user" .
  ```
  เจอแค่ใน `src/generator.py` สองบรรทัด ไม่มีที่ไหนใน `prompt_templates.py` เลย —
  ยืนยันว่า `.split("reference data :")` จะได้ `len(parts) == 1` เสมอ
- **ผลกระทบ:** ตอน `USE_LLM = False` หรือ LLM ต่อไม่ได้แล้ว fallback มาที่ `NoLLM`
  ระบบจะตอบ `config.NO_CONTEXT_MESSAGE` ("ขออภัย ไม่พบข้อมูลที่เกี่ยวข้อง") **ทุกครั้ง**
  แม้ retrieve เจอ chunk ที่ถูกต้องแล้วก็ตาม — เป็น hallucination กลับด้าน (บอกว่าไม่รู้
  ทั้งที่ระบบรู้)
- **แนวทางแก้ไข:** เปลี่ยน marker ใน `NoLLM.chat()` ให้ตรงกับ `USER_PROMPT` จริง
  เช่น split ด้วย `"ข้อมูลอ้างอิง:"` และ `"คำถามของผู้ใช้:"`

**P11 — fallback เมื่อ LLM ล้มกลางคันคืนคำตอบดิบเงียบ ๆ**

`Generator.generate()` บรรทัด 88-92 ถ้า `self.llm.chat(messages)` throw exception จะ fallback
เป็น `chunks[0]["answer"]` (คำตอบดิบชิ้นแรกเฉย ๆ ไม่มีการสังเคราะห์/อ้างอิงหลายแหล่ง) โดยมี
`print` debug ที่**ถูกคอมเมนต์ทิ้งไว้** (`#print(f"[llm] เรียกไม่สำเร็จ ...`) — ผู้ใช้ไม่รู้เลยว่า
LLM ล้มเหลว

- **แนวทางแก้ไข:** เปิด log บรรทัดที่ถูกคอมเมนต์ไว้ หรือใส่ flag ในผลลัพธ์
  (`"llm_failed": True`) ให้ฝั่งแสดงผล/ประเมินผลรู้สถานะจริง

**ปัญหาที่เกี่ยวข้อง (ตรวจแล้ว):** `LLM_PROVIDER = "ollama"` ชี้ไป
`http://localhost:11434/v1` เป็นค่า default — ถ้าไม่มี Ollama รันอยู่ `LLM()` จะ throw
ตอน init, `get_llm()` จับ exception แล้ว fallback เป็น `NoLLM()` ซึ่งพัง (P1) รวมกันแล้ว
ระบบล่มเงียบทั้งสาย ผู้ใช้เห็นแค่ "ไม่พบข้อมูล" โดยไม่รู้ว่าจริง ๆ คือ LLM ต่อไม่ติด

---

### 3.8 Retrieval — เกณฑ์คะแนนขั้นต่ำ (`src/hybrid_retriever.py`) — P10

`HybridRetriever.retrieve()` คืน `top_k` ชิ้นที่คะแนนสูงสุดเสมอ ไม่มีการเช็คว่าคะแนนต่ำสุด
ผ่านเกณฑ์หรือไม่ — คำถามที่ไม่เกี่ยวกับมือถือเลย (นอกคลังข้อมูลทั้งหมด) ก็จะได้ chunk
"ใกล้เคียงที่สุดเท่าที่มี" กลับมาเสมอ แล้วส่งเข้า LLM เป็น context ทั้งที่ไม่เกี่ยวข้องจริง
เปิดช่องให้ LLM หลอนคำตอบจาก context ที่ผิดโดเมน

- **วิธีตรวจสอบ:** ลองถามคำถามนอกโดเมนสิ้นเชิง (เช่น "สูตรทำต้มยำกุ้ง") ผ่าน
  `RAGPipeline.ask()` แล้วดูว่า `chunks` ที่คืนมามีคะแนนต่ำแค่ไหนแต่ก็ยังถูกส่งเข้า
  `Generator.generate()` เหมือนเดิม (เพราะ `generate()` เช็คแค่ `if not chunks`)
- **แนวทางแก้ไข:** เพิ่ม threshold ขั้นต่ำของ `score`/`dense_score` ใน `retrieve()`
  หรือ `generate()` ถ้าคะแนนสูงสุดต่ำกว่าค่าที่ตั้งไว้ ให้ตอบ `NO_CONTEXT_MESSAGE`
  แทนที่จะพึ่ง `SYSTEM_PROMPT` ข้อ 2 ("ถ้าข้อมูลไม่พอ ให้ตอบไม่รู้") อย่างเดียว
  ซึ่งเป็นแค่การขอร้อง LLM ไม่ใช่การบังคับที่ระดับโค้ด

---

### 3.9 Memory / Follow-up detection (`src/memory.py`) — P9

```python
markers = ("แล้ว", "มัน", "อันนั้น", "อันนี้", "ต่อ", "อีก", "ทำไม", "ล่ะ")
return len(text) < 30 and text.startswith(markers)
```

- **ปัญหา:** ใช้ `str.startswith()` กับคำจำกัด 8 คำ — คำถามต่อเนื่องที่ไม่ได้ขึ้นต้นด้วย
  คำเหล่านี้ (เช่น "แบตนี้เสียหรือยัง", "ค่าใช้จ่ายเท่าไหร่") จะไม่ถูกจัดเป็น follow-up
  ทั้งที่จริงพึ่งบริบทก่อนหน้า และคำว่า `"อีก"` ที่ต้นประโยคก็ไม่ได้แปลว่าเป็น follow-up
  เสมอไป (false positive ได้เช่นกัน) heuristic นี้หลุดง่ายทั้งสองทาง
- **ผลกระทบต่อเนื่อง:** เมื่อ `is_followup()` ตัดสินผิดเป็น False ทั้งที่เป็นคำถามต่อเนื่อง
  จริง `query_transform.transform()` จะไม่ได้รับ `history` ไปช่วย rewrite คำถามให้สมบูรณ์
  → `retrieve()` ค้นด้วยคำถามสั้น ๆ ที่ไม่มีหัวข้อ → retrieval พลาด (ดู 3.7/P10 ต่อ)
- **แนวทางแก้ไข:** ใช้ LLM ช่วยตัดสินว่าเป็น follow-up หรือไม่ (เชื่อถือได้กว่า keyword list)
  หรือขยาย marker list + ใช้ heuristic เสริม เช่น ความยาวประโยคสั้นและไม่มีคำนามหลัก

**จุดที่ออกแบบไว้ดีแล้ว:** เก็บ `first_topic` ก่อนตัดข้อความเก่าทิ้ง (`forget_old_messages()`)
กันบทสนทนายาว ๆ หลุดหัวข้อตั้งต้น

---

### 3.10 การประเมินผล / Evaluation (`evaluation/`) — P12, P13

**ตรวจแล้ว: golden set สอดคล้องกับ chunk store จริง (ต่างจากเคสตัวอย่างที่เจอปัญหาโดเมนไม่ตรงกัน)**

```python
gs = json.load(open("data/golden_set.json", encoding="utf-8"))
ch = json.load(open("vector_db/chunk_store.json", encoding="utf-8"))
it = gs["items"][0]
print(it["question"])                              # "ฟังก์ชัน Fast Charging ... "
print(ch[it["relevant_chunk_ids"][0]]["question"])  # ตรงกันเป๊ะ chunk 3
```

ผลจริง: คำถามใน golden set ตรงกับคำถามใน chunk store 100% — `data/golden_set.json` มี
60 ข้อ ครบทั้ง 30 หมวดของคลังข้อมูลมือถือ **ไม่มีปัญหาโดเมนไม่ตรงกัน** เหมือนโปรเจกต์อื่น
ที่เคยเจอ (ระบบนี้จัดการ P1 ระดับ data-domain-consistency ได้ถูกต้องแล้ว)

**P13 — variant `slang` ครอบคลุมน้อย**

```
total 60 has slang variant 20 has partial variant 50
```

- **สาเหตุ:** `TO_SLANG` ใน `build_golden_set.py` มีแค่ 6 คำ (`แบตเตอรี่→แบต`,
  `สมาร์ตโฟน→มือถือ`, ...) คำถามที่ไม่มีคำเหล่านี้เลยจะไม่ได้ variant `slang`
  (ตรรกะ `if slang != question: variants["slang"] = slang`)
- **ผลกระทบ:** ผลประเมิน `by_variant["slang"]` วัดจากแค่ 1 ใน 3 ของชุดข้อสอบ ตัวแทน
  ความสามารถรับมือคำแสลงจริงของระบบยังไม่ครบถ้วน
- **แนวทางแก้ไข:** ขยาย `TO_SLANG` ให้ครอบคลุมศัพท์เทคนิคหลักของทุกหมวด (30 หมวด)
  ไม่ใช่แค่แบตเตอรี่/พื้นที่เก็บข้อมูล

**P12 — `eval_retrieval.py` แก้ค่า `config` ระดับ global โดยไม่มี `try/finally`**

```python
config.USE_HYBRID = use_bm25
...
config.USE_HYBRID = original_hybrid     # คืนค่าเดิมตอนท้าย
```

- **ปัญหา:** ถ้าลูปกลางทางเกิด exception (เช่น LLM/reranker พลาด) `config.USE_HYBRID`
  จะค้างเป็นค่าที่ผิด กระทบการรันครั้งถัดไปในโปรเซสเดียวกัน (เช่นใน notebook หรือรัน
  eval_generation ต่อจาก eval_retrieval)
- **แนวทางแก้ไข:** ใช้ `try/finally` ครอบ หรือส่ง flag เป็นพารามิเตอร์ของ `retrieve()`
  แทนการพึ่ง global state

**เพิ่มเติม: ยังไม่เคยรัน evaluation จริง**

โฟลเดอร์ `outputs/` ที่แนบมามีแค่ `chunks.json`, `embeddings.npy`, `extracted_text.json`,
`retrieval_results.json` — **ไม่มี `eval_retrieval.json` หรือ `eval_generation.json`**
แปลว่า `python -m evaluation.eval_retrieval` และ `python -m evaluation.eval_generation`
ยังไม่เคยถูกรันกับดัชนีชุดปัจจุบันเลย ตัวเลขคุณภาพจริง (Hit@k, MRR, nDCG, faithfulness)
ของระบบจึงยังไม่มีให้ดูอ้างอิงในของที่ส่งมา

**metric `faithfulness` / `correctness` เป็น word-overlap หยาบ**

`eval_generation.word_overlap()` ใช้ `tokenize()` ตัวเดียวกับ BM25 — ถ้าไม่มี `pythainlp`
(3.5) การนับคำซ้อนจะยิ่งเพี้ยน คำตอบที่เรียบเรียงใหม่ (paraphrase) จะได้ faithfulness ต่ำ
ทั้งที่ถูกต้อง

- **แนวทางแก้ไข:** ยอมรับข้อจำกัดในรายงาน หรือใช้ LLM-as-judge (มี `JUDGE_PROMPT`
  เตรียมไว้แล้วใน `prompt_templates.py` แต่ยังไม่ถูกเรียกใช้จากที่ไหนเลย)

---

### 3.11 การจัดการเวอร์ชันของดัชนี (`src/index_meta.py`, `config.py`) — P3

**ยืนยันแล้วจากไฟล์จริง: ไม่มี `index_meta.json` ตัวเตือน index ล้าสมัยจึงไม่ทำงาน**

- **หลักฐาน:** โฟลเดอร์ `vector_db/` มีแค่ `document.index`, `chunk_store.json`,
  `bm25_index.pkl` — **ไม่มี `index_meta.json`**
- **สาเหตุ:** `find_problems()` เขียนไว้ว่า

  ```python
  if not os.path.exists(config.INDEX_META_FILE):
      return []       # ยังไม่เคยบันทึก ตรวจไม่ได้ แต่ไม่ถือว่าผิด
  ```

  เมื่อไม่มีไฟล์ meta จะคืน list ว่าง → `warn_if_stale()` ถือว่า "ไม่มีปัญหา" ทั้งที่
  `build_index.py` บรรทัด 77 มี `index_meta.save(len(chunks))` เรียกอยู่จริงตอนท้าย
  pipeline — แปลว่าดัชนีชุดที่แนบมาน่าจะถูกสร้างด้วยรันครั้งที่ไฟล์ meta ถูกลบทิ้ง/ไม่ได้
  ก็อปมาด้วยตอนแพ็ค `.rar`
- **ผลกระทบ:** แก้ `data/Phone_qa.txt`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, หรือ
  `EMBEDDING_MODEL_NAME` แล้วลืมรัน `build_index.py` — ระบบจะ **ไม่เตือน** และตอบจาก
  ดัชนีเก่าเงียบ ๆ (นี่คือสถานการณ์ที่ `main.py` บรรทัด `index_meta.warn_if_stale()`
  ตั้งใจจะดักไว้ แต่ดักไม่ได้เพราะไฟล์ meta หายไปก่อน)
- **วิธีตรวจสอบ:**
  - `ls vector_db/` — ไม่เห็น `index_meta.json` จริง
  - แก้ไฟล์ `data/Phone_qa.txt` (เพิ่มบรรทัดว่าง) แล้วรัน `python main.py` — ไม่มีคำเตือนใด ๆ
- **แนวทางแก้ไข:**
  1. รัน `python build_index.py` ใหม่ (จะเรียก `index_meta.save()` ให้เองครบ pipeline)
  2. ปรับ `find_problems()` ให้กรณี "ไม่มี meta" คืนคำเตือนแทนการเงียบ เช่น
     `["ยังไม่มี index_meta.json — ไม่สามารถยืนยันว่าดัชนีตรงกับ dataset"]`

**ปัญหาที่อาจเกิด: `config.py` เป็น global state ที่ถูกแก้ระหว่างรัน**

`eval_retrieval.py` เขียนทับ `config.USE_HYBRID` ตอน runtime (ดู P12) ทำให้พฤติกรรมของ
ระบบขึ้นกับลำดับการ import/เรียก — debug ยาก

- **แนวทางแก้ไข:** ระยะยาวควรทำ config เป็น dataclass/พารามิเตอร์ที่ส่งเข้า `RAGPipeline`
  ไม่ใช่โมดูล mutable ระดับ global

---

### 3.12 Environment / Dependencies — P14, P15

**P14 — ไม่มี `requirements.txt` / `README.md`**

โปรเจกต์ต้องใช้ `faiss-cpu`, `rank-bm25`, `sentence-transformers`, `openai`, `numpy`,
`pythainlp` (และ `torch` ตามมาจาก sentence-transformers) แต่ไฟล์ที่แนบมาไม่มีไฟล์ระบุ
dependency หรือ README เลย

- **ผลกระทบ (ตรวจแล้ว):** บนสภาพแวดล้อมที่ใช้ตรวจงานนี้พบว่า **`faiss`, `rank_bm25`,
  `pythainlp`, `openai`, `sentence-transformers` ยัง import ไม่ได้เลย** จนกว่าจะติดตั้งเอง —
  รันคนละเครื่อง/คนละ venv จะพังทันทีตั้งแต่ `import` แรกของ `build_index.py`
- **แนวทางแก้ไข:** เพิ่มไฟล์ `requirements.txt`:
  ```
  faiss-cpu
  rank-bm25
  sentence-transformers
  openai
  numpy
  pythainlp
  ```
  และเขียน README สั้น ๆ ว่าต้องมี Ollama + `ollama pull llama3.1:8b` รันอยู่ (ค่า default
  `LLM_PROVIDER = "ollama"`) หรือแก้ `LLM_PROVIDER` เป็น `"openai"` / `"gemini"` พร้อมตั้ง
  environment variable ของ API key (`OPENAI_API_KEY` / `GOOGLE_API_KEY`)

**P15 — `UnicodeEncodeError` ตอน print ภาษาไทยบน Windows (แก้แล้ว)**

- **ปัญหาที่เคยเกิด:** บน Windows `sys.stdout` ใช้ code page ไม่ใช่ UTF-8 โดย default
  การ `print()` ข้อความไทยทำให้เกิด `UnicodeEncodeError: 'charmap' codec can't encode ...`
- **การแก้ไขที่ทำไปแล้ว (`config.py` บรรทัด 12-14):**
  ```python
  for _s in (sys.stdout, sys.stderr):
      if hasattr(_s, "reconfigure"):
          _s.reconfigure(encoding="utf-8")
  ```
- **การป้องกันที่ทำเพิ่ม:** ทุกจุดที่เปิดไฟล์ (`document_loader.py`, `vector_store.py`,
  `index_meta.py`, `build_index.py`, evaluation ทั้งหมด) ระบุ `encoding="utf-8"` และ
  `json.dump(..., ensure_ascii=False)` ทำให้ไฟล์ผลลัพธ์อ่านภาษาไทยได้ตรง

---

### 3.13 Code hygiene (ไม่กระทบการทำงาน แต่ควรทำความสะอาด)

- คอมเมนต์/docstring ใน `src/retriever.py:12`, `src/rag_pipeline.py:21`,
  `src/memory.py:61`, `src/hybrid_retriever.py:34` ยังเป็นตัวอย่างจากโดเมนเดิม
  "สุขภาพทางเพศ" (`"What should I do if a condom breaks?"`, `"PrEP กับ PEP"`)
  ทั้งที่ dataset ปัจจุบันเป็นเรื่องมือถือล้วน — ตรวจแล้วว่า **ไม่กระทบข้อมูล/golden set
  จริง** (ต่างจากเคสที่ dataset ถูกเปลี่ยนโดเมนแล้วลืมสร้าง golden set ใหม่) แต่ทำให้คน
  อ่านโค้ดใหม่สับสนว่าโปรเจกต์นี้ทำเรื่องอะไรกันแน่ ควรอัปเดตคอมเมนต์ให้ตรง domain จริง
- `src/retriever.py` (dense-only retriever แบบง่าย) ไม่ถูก import ใช้งานที่ไหนใน
  `rag_pipeline.py` เลย (ตัวจริงใช้ `src/hybrid_retriever.HybridRetriever` แทน) เป็น
  dead code ที่ค้างมาจาก lab ขั้นต้น ควรลบหรือย้ายไปโฟลเดอร์ `labs/` ให้ชัดเจนว่าเป็น
  ของสำหรับศึกษา ไม่ใช่ของ production pipeline

---

## 4. ลำดับความสำคัญในการแก้ไข

1. **P1** — แก้ `NoLLM` ให้โหมด `USE_LLM = False` และ fallback เมื่อ LLM ล่มกลับมาใช้งานได้จริง
2. **P2** — เอาคอมเมนต์ที่ปิดการแสดง sources ใน `main.py` ออก ให้ `SHOW_SOURCES` ทำงานจริง
3. **P3** — รัน `build_index.py` ใหม่ให้ได้ `index_meta.json` + ปรับ `find_problems()` ให้เตือนเมื่อไม่มี meta แทนเงียบ
4. **P14** — เพิ่ม `requirements.txt` + README (`pip install pythainlp faiss-cpu rank-bm25 sentence-transformers openai`) แล้ว build ใหม่
5. **P6, P10** — เปิด `USE_RERANK=True`, เพิ่มเกณฑ์คะแนนขั้นต่ำกันคำถามนอกโดเมนได้ context ปลอม ๆ
6. **P8** — เพิ่ม assert ความสอดคล้องของดัชนี 3 ชุดตอนโหลด
7. **P9, P11, P4, P5, P7, P12, P13** — ปรับปรุงคุณภาพรอง (follow-up detection, log fallback, chunking ตามประโยค, SLANG_MAP word-boundary, multi-line answer parsing, config try/finally, ขยาย TO_SLANG)

## 5. สรุป

โครงสร้างอัลกอริทึมของระบบนี้วางไว้ค่อนข้างครบและดี — hybrid retrieval (BM25+dense+RRF),
reranking, query transform สามระดับ (rewrite/multi-query/HyDE), citation แบบ `[n]`,
conversation memory, และชุด evaluation ที่วัด **retrieval** (Hit/Recall/Precision/MRR/nDCG)
แยกจาก **generation** (faithfulness/correctness/relevance) ล้วนออกแบบมาสมเหตุสมผล และ
golden set ก็ตรวจสอบแล้วว่าสอดคล้องกับข้อมูลจริง (ไม่มีปัญหาโดเมนไม่ตรงแบบที่มักเจอในงาน
ลักษณะนี้)

ปัญหาที่พบส่วนใหญ่จึงไม่ใช่ปัญหาการออกแบบอัลกอริทึม แต่เป็น **จุดต่อระหว่างไฟล์ที่ไม่ตรงกัน
และฟีเจอร์ที่ถูกปิด/คอมเมนต์ทิ้งเงียบ ๆ** — โดยเฉพาะ `NoLLM` ที่ parse ผิด prompt (P1),
`SHOW_SOURCES` ที่ไม่มีผลจริง (P2), และ `index_meta.json` ที่หายไปทำให้การป้องกัน index
ล้าสมัยใช้งานไม่ได้ (P3) ทั้งสามจุดนี้เป็นบั๊กที่ยืนยันได้จากโค้ดจริงและกระทบผู้ใช้โดยตรง
แม้ระบบจะยังทำงานได้โดยไม่ error ก็ตาม — เมื่อแก้ตามลำดับความสำคัญข้างต้น ระบบจะโปร่งใส
และวัดผลได้อย่างมีความหมายมากขึ้นมาก
