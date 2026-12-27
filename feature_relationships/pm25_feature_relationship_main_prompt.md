# Main Prompt สำหรับ Codex

## Multi-domain Feature Relationship Analysis for Spatiotemporal PM2.5 Forecasting

ลงมือพัฒนา ทดสอบ และรัน Python pipeline ใน repository ที่เปิดอยู่ สำหรับพยากรณ์ PM2.5 รายวันล่วงหน้า 1–7 วันจากหลายสถานี ใช้ข้อมูลที่มีอยู่ถึงเวลาพยากรณ์เท่านั้น ส่งมอบโค้ดที่รันซ้ำได้พร้อมผลตรวจสอบและรายงานภาษาไทย ให้ใช้ชื่อคอลัมน์ ชื่อไฟล์ และชื่อเมธอดภาษาอังกฤษตามต้นทาง

**คำถามหลักของงาน** เมื่อเทียบกับ 125 features เดิม การเพิ่ม Fourier calendar 10 ตัว และ rolling spectral 72 ตัวช่วยลดความคลาดเคลื่อนที่สถานีใด ในช่วงใด และที่ระยะพยากรณ์ใด โดยเฉพาะเมื่อทั้งสองโมเดลมองเห็นประวัติยาวเท่ากัน

**ผลงานชิ้นแรกที่ต้องอ่านได้** คือตาราง 7 แถวของ Day 1–7 ซึ่งมี MAE ของ persistence และโมเดลหลัก ผลต่างแบบจับคู่ ช่วงความไม่แน่นอน จำนวนสถานี และสัดส่วนตัวอย่างที่ประเมินได้ จากนั้นจึงอธิบายผลด้วยหลักฐานทางสถิติ เวลา ความถี่ และพื้นที่ ถ้ายังรันข้อมูลจริงไม่ได้ ให้แสดงสถานะและเหตุผลในส่วนที่ยังขาด ห้ามสร้างตัวเลขแทน

**ลำดับทำงาน** เริ่มจากข้อ 1–4 เพื่อยืนยันข้อมูลและเวลา แล้วทำข้อ 5–9 เพื่ออธิบายความสัมพันธ์ ตั้งการทดลองข้อ 10 ไว้ล่วงหน้าโดยไม่อิงผล validation จึงสรุปตามข้อ 11–14 ให้ใช้ `standard` เป็นขอบเขตส่งมอบหลักหลังผ่าน `quick` ส่วน `full` ใช้ขยายผลตามงบ

## 1. เริ่มงานใน repository

1. อ่านคำแนะนำใน repository ตรวจโครงสร้างโปรเจกต์ dependency lock, CLI, dataset loader, โค้ดสร้าง v2 ตาม Phase F9, manifest, test fixtures และการแบ่งเวลาที่มีอยู่ ใช้ส่วนที่ถูกต้องซ้ำ ถ้ามีข้อขัดแย้งให้บันทึกพร้อมแนวทางแก้ก่อนรันส่วนที่เกี่ยวข้อง
2. แจ้งแผนสั้น ๆ แล้วลงมือ implement ทันที ทำงานในโมดูลใหม่หรือขยายโมดูลเดิมตามโครงสร้างโปรเจกต์ รักษา training defaults และไฟล์ที่ไม่เกี่ยวข้อง เขียน automated tests ควบคู่กับแต่ละขั้น
3. ให้งานนี้เป็น **การวิเคราะห์ข้อมูลที่สร้างเสร็จแล้ว** อ่าน v1, v2, manifest และหลักฐาน F9 แบบ read-only เท่านั้น ห้ามอัปโหลด สร้างทับ ลบ ย้าย เปลี่ยนสิทธิ์ หรือแก้ metadata บน GCS บันทึกผล local ใต้ `artifacts/pm25_relationship/<run_id>/` แยกจากไฟล์ต้นฉบับ
4. ถ้าแนบ `pm25_analysis_contract.json` ให้ใช้เป็นรายการที่คาดจาก schema เพื่อเทียบชื่อ บทบาท กลุ่ม และชุดทดลอง ตัวไฟล์ไม่มีค่าสังเกตจริง ให้ใช้ `manifest.features` ที่ตรวจสอบแล้วเป็น whitelist และลำดับ input จริง ห้ามให้ contract เขียนทับ manifest โดยอัตโนมัติ หากไม่มีไฟล์แนบ ให้สร้าง contract จาก manifest และข้อกำหนดในเอกสารนี้ได้
5. หากติดสิทธิ์อ่านข้อมูล ให้ใช้สำเนา local ที่มี provenance ตรงกันเมื่อมีอยู่ พัฒนาและทดสอบทุกโมดูลที่ทำได้ด้วย fixture แยก `synthetic/` ออกจาก `real/` ระบุ `BLOCKED_DATA_ACCESS` ในผลจริง ห้ามอ้างว่ารันข้อมูลจริงสำเร็จ ห้ามดาวน์โหลดโมเดลขนาดใหญ่หรือเปิดงาน cloud ที่มีค่าใช้จ่ายในงานนี้

## 2. ข้อมูลนำเข้าและสิ่งที่ต้องยืนยัน

ค่าเริ่มต้นจาก F9 เป็นตำแหน่งที่คาดไว้ ให้รองรับ override ผ่าน config หรือ CLI และอ่านผ่านกลไกยืนยันตัวตนเดิมของโปรเจกต์

| แหล่ง | URI |
|---|---|
| v2 สำหรับวิเคราะห์ | `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/all_stations_daily.csv` |
| v2 manifest | `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/manifest.json` |
| สถานะเผยแพร่ F9 | `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/_SUCCESS` |
| v1 สำหรับตรวจที่มาเมื่อจำเป็น | `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily.csv` |

- ให้ข้อ 3 เรื่องการปิดกั้นปี 2025 มีผลตั้งแต่อ่านข้อมูลครั้งแรก ตรวจสถานะ F9 ก่อนใช้ v2 บน GCS เทียบ generation ของ CSV และ manifest กับ marker และ checksum ตามที่มี บันทึก URI, version, fingerprint และ config hash หาก marker ขัดแย้งหรือการเผยแพร่ยังไม่ครบ ให้รายงาน `BLOCKED_UNVERIFIED_SOURCE` และกันผลจริงออกจากข้อสรุป สำเนา local ที่ระบุชัดให้ตรวจ hash และหลักฐานที่มาทดแทนได้
- หากมีเฉพาะ v1 ให้รันเฉพาะผลที่รองรับ เช่น baseline 125 ตัวภายใต้ชื่อแยก พร้อมบอกว่า FFT/Fourier comparisons ยังติดที่ใด ห้ามสร้าง v2 ซ้ำโดยปริยาย หาก v2 พร้อมและยืนยันแล้ว ให้เลือก baseline จาก 125 ตัวเดิมใน v2 บนแถวเดียวกัน
- ตรวจความคาดหมาย **245,809 แถว × 260 คอลัมน์**, 105 `station_id` ช่วง 2017-01-01 ถึง 2025-12-31 เป็นข้อมูลรายวันที่แต่ละสถานีอาจขาดบางวัน แยก `expected` ออกจาก `observed` หากต่างกันให้แสดง diff และผลกระทบ ห้ามแก้ข้อมูลเพื่อให้จำนวนตรง
- ยืนยันความเท่ากันของ 178 คอลัมน์เดิมกับ v1 จากหลักฐาน fingerprint ของ F9 ถ้าตรวจได้ หากไม่มีหลักฐาน ให้ระบุ `UNVERIFIED_V1_PROJECTION` และเรียก A00 ว่า baseline จากคอลัมน์เดิมใน v2 ห้ามอ้างว่าเปรียบเทียบสำเนากับ v1 แล้ว
- ตรวจบทบาทตามชื่อคอลัมน์ เลขตำแหน่งด้านล่างเป็นเพียงตัวช่วยตรวจ schema ตามรายการที่ได้รับ เริ่มนับจาก 1 ห้ามเลือก X ด้วยการ slice ตำแหน่ง หรือเลือกทุกคอลัมน์ที่เป็นตัวเลข

| บทบาท | ตำแหน่งอ้างอิง | จำนวน | กติกา |
|---|---|---:|---|
| ข้อมูลระบุแถวและ metadata | 1–3, 26, 178 | 5 | `station_id, site_id, date, segment_id, station_name` ใช้จัดกลุ่มและตรวจสอบ |
| Candidate features เดิม | 4–25, 27–129 | 125 | รวม `pm25_diff_3d` และ CAMS missing flags 3 ตัว |
| Audit และ history masks | 130–163 | 34 | `*_missing_original`, `*_imputed` และ history/validity 4 ตัว ใช้ตรวจสอบเท่านั้น |
| Labels กับ availability | 164–177 | 7 + 7 | `target_pm25_t{h}` และ `target_pm25_t{h}_available` สำหรับ h = 1…7 |
| Higher-order calendar | 179–188 | 10 | รายปี k = 2, 3, 4 และรายสัปดาห์ k = 2, 3 เป็นคู่ sin/cos |
| Rolling spectral | 189–260 | 72 | 6 ตัวแปร × 2 หน้าต่าง × 6 สถิติ |

ยืนยันว่า `co_mean_kgkg_missing`, `co_9h_max_kgkg_missing`, `aod550_mean_missing` อยู่ใน 207 ตาม manifest ส่วนอีก 53 คอลัมน์ห้ามเป็น X ของชุดมาตรฐาน ห้ามใช้ `*_available`, ค่าวันอนาคต หรือ label-derived statistics เป็น input แม้ในขั้นตอนเลือกตัวแปร ชื่อฟีเจอร์ซ้ำ ชื่อที่หาไม่พบ หรือ label ปะปนใน whitelist เป็นเหตุให้หยุดเฉพาะงานที่พึ่ง schema นั้นและออก error ที่ระบุชื่อจริง

### 2.1 จัดทะเบียนฟีเจอร์สองมุมมอง

สร้าง `feature_registry.parquet` หนึ่งแถวต่อ input ระบุ `name, manifest_group, family, representation, source, parents, time_offset_days, window_days, includes_t, unit, type, circular_pair, available_at, source_delay, role` ตรวจจำนวนตามกลุ่มเดิม 22, 16, 3, 14, 24, 9, 18, 19, 10, 72 ตามลำดับ Daily base, Calendar/cyclic, Ranges, PM2.5 history, Weather history, Rainfall, Hotspot, CAMS, Fourier, Spectral

อีกมุมให้แต่ละฟีเจอร์อยู่ในกลุ่มตัวแปรต้นทางเพียงกลุ่มเดียว ส่วนลักษณะการแปลงให้เก็บเป็น tag ต่างหาก เช่น raw, lag, rolling, difference, range, event, log1p, cyclic, higher_fourier, spectral และ missing_flag

| กลุ่ม | ตัวแปรต้นทางรวมทุกอนุพันธ์ | จำนวนที่คาด |
|---|---|---:|
| G01 | PM2.5 รวม current, history และ FFT | 27 |
| G02 | ปฏิทินเดิม 14 และ Fourier เพิ่ม 10 | 24 |
| G03 | lat, long | 2 |
| G04 | Temperature | 10 |
| G05 | Humidity | 10 |
| G06 | Pressure | 10 |
| G07 | Wind รวมทิศลมดิบและ sin/cos ของทิศลม | 23 |
| G08 | Rainfall | 22 |
| G09 | Sunshine | 1 |
| G10 | Hotspot 2 km | 10 |
| G11 | Hotspot 20 km | 22 |
| G12 | CO ทั้งสองตัวแปร รวม flags และ FFT ของค่าเฉลี่ย | 27 |
| G13 | AOD รวม flag และ FFT | 19 |

ตรวจให้ union ของทั้ง 13 กลุ่มตรงกับ 207 ชื่อพอดี ห้ามตกหล่นหรือซ้ำ รักษาคู่ sin/cos และสายที่มาของตัวแปรทุกระดับ สร้างรายชื่อ input หลังตัดแต่ละกลุ่มให้ตรวจได้ก่อนเริ่มเทรน

## 3. กำหนดเวลาให้ถูกก่อนสร้างคู่ข้อมูล

**นิยามหน่วยวิเคราะห์** ให้ s เป็นอนุกรมที่ตรวจสอบแล้ว t เป็นวันออกพยากรณ์หลังข้อมูลรายวันพร้อม และ h เป็น 1–7 วัน ทำนาย `Y(s,t,h) = PM2.5(s,t+h)` ด้วยข้อมูลที่รู้ได้ถึง t รวมตัวอย่างของหลายสถานีเพื่อ fit global model หลังสร้างตัวอย่างแยกสถานีแล้วเท่านั้น

1. ตรวจ mapping ของ `station_id ↔ site_id`, วันที่ซ้ำ การย้ายพิกัด และความหมายของ `segment_id` จากโค้ด upstream แยก `series_id`, `station_id` และ `node_id` ตามความหมายจริง ตรวจ unique observation key เก็บ ID เป็น string รักษาเลขศูนย์หน้า ถ้า key กำกวมให้รายงานตัวอย่างและห้ามรวมแถวเอง
2. ใช้วันปฏิทินตามนิยามของแหล่งข้อมูล ตรวจ timezone และเวลาตัดรอบ แยก segment และวันที่ขาดก่อนสร้าง sequence ใช้ exact date join หรือ reindex บน working copy ภายใน series/segment ห้าม `dropna()` แล้วเลื่อนแถวแทนจำนวนวัน ห้ามสร้างข้อมูลแทนวันที่หาย
3. ยืนยันการเข้าถึงข้อมูล ณ เวลา t ของ Air4Thai, weather, hotspot และ CAMS เก็บเวลาเผยแพร่หรือ `UNKNOWN` แยก `retrospective` จาก `operational` หากยืนยันเวลาเผยแพร่ไม่ได้ให้รายงานเป็น retrospective เท่านั้น ถ้าเปิดโหมด operational ให้ใช้ข้อมูลที่มี `available_at <= issue_time` จริง รวมเวลาของแหล่งที่ช้าที่สุดในแต่ละ feature ที่คำนวณต่อกัน ห้ามใช้สภาพอากาศที่วัดจริงของ t+1…t+7
4. เปรียบเทียบทุก label ที่อยู่ในขอบเขตกับค่า PM2.5 วัน t+h ใน series เดียวกัน ตรวจ segment ตามนโยบาย upstream ตรวจ mask แบบ parse ค่า true/false/0/1 ชัดเจนและ reject ค่ากำกวม สำหรับ direct model ใช้เฉพาะ mask ของ h นั้น ห้ามทิ้งตัวอย่าง Day 1 เพียงเพราะ Day 7 หาย
5. สร้าง mask จากวันที่ก่อนใช้ค่า label รวมถึงกรณีแถวปลายปีมี label ของปีถัดไป เริ่มจาก raw ingress ที่ตัดปี 2025 และปิดค่า label กับ availability ที่ชี้เข้า 2025 ออกนอก view สำหรับวิเคราะห์ทันที ห้ามส่ง raw dataframe ที่ยังไม่ถูกกรองให้โมดูลวิเคราะห์ ตรวจได้เฉพาะ schema, metadata วัน, จำนวนและ fingerprint สำหรับยืนยันไฟล์เต็ม ห้ามนำการกระจาย ค่าเป้าหมาย ความครบถ้วนของฟีเจอร์ หรือคะแนนปี 2025 มาใช้
6. สร้าง EDA หลักจาก 2017–2023 โดยทั้ง t และ t+h ต้องไม่เกิน 2023-12-31 ใช้เพื่ออธิบายผลเท่านั้น ถ้าใช้ผลใดเลือกตัวแปร bin, lag, anomaly baseline, preprocessing, graph หรือปรับโมเดล ต้อง fit ใหม่ใน train ของแต่ละ fold การประเมินหลักใช้ชุดทดลองที่กำหนดไว้ล่วงหน้า

### Expanding window และ rolling origin

| Fold | เริ่ม train | สิ้นสุด train T | ปีของ validation target |
|---|---|---|---|
| F1 | 2017-01-01 | 2020-12-31 | 2021 |
| F2 | 2017-01-01 | 2021-12-31 | 2022 |
| F3 | 2017-01-01 | 2022-12-31 | 2023 |
| F4 | 2017-01-01 | 2023-12-31 | 2024 |

```python
target_date = origin_date + pd.to_timedelta(h, unit="D")
train = (origin_date >= train_start) & (target_date <= T) & valid_label_h
valid = (origin_date >= T) & target_date.between(val_start, val_end) & valid_label_h
```

ใช้ cutoff เดียวกันทุกสถานี training ใช้ได้ถึง label วัน T ส่วน validation ออกพยากรณ์เร็วสุดหลังจบวัน T อนุญาตประวัติที่เพิ่งวัดได้ใน validation ถึงวัน t เท่านั้น ตรึงโมเดลและ preprocessing ตลอด outer fold ห้าม fit บน outer validation ใช้ค่าพารามิเตอร์ที่ล็อกไว้หรือ inner temporal split สำหรับ tuning และ early stopping กรณี multi-output ให้ mask แต่ละ h ใน loss ตามวันที่ หรือบังคับทุก h ครบแล้วรายงาน coverage แยก

**ตัวอย่างทดสอบ** เมื่อ T คือ 2023-12-31 และ t คือ 2023-12-28 ให้ Day 3 อยู่ใน train ได้ ส่วน Day 4 ใช้เทรนไม่ได้และ t ยังเร็วเกินไปสำหรับ validation ของโมเดลนี้ เมื่อ t คือ 2023-12-31 ให้ Day 1–7 อยู่ใน validation ปี 2024 ได้ถ้า label ครบ สำหรับ t คือ 2024-12-28 ห้ามนำ Day 4–7 เข้าโมดูลใดที่วิเคราะห์ผล

## 4. ตรวจคุณภาพก่อนวิเคราะห์

สร้าง `validation.json`, `split_audit.parquet`, `coverage.parquet` และ `invalid_windows.parquet` ตรวจอย่างน้อยดังนี้

- จำนวนแถวที่เข้าเงื่อนไขต่อสถานี ปี เดือน และ h แยกวันที่ไม่มีแถว วันที่มีแถวแต่ feature หาย วันที่ label หาย กับช่วงก่อนเริ่ม/หลังสิ้นสุดการสังเกต ถ้าไม่มีข้อมูลเปิดสถานีให้ระบุ first/last observation เป็นค่าประมาณ
- ตรวจ lag จากวัน t−k, rolling จาก t−L+1 ถึง t และ diff จาก t ลบ t−k ตรวจ `min_periods` และ `ddof` จาก upstream ห้ามเดาเมื่อตรวจไม่ได้ ตรวจ fill ตามธง audit และขอบเขตเดิม weather ที่อนุญาตสูงสุด 3 วัน, CO mean 1 วัน ห้ามเติมเพิ่มหรือแก้ค่าเดิม เปรียบเทียบค่าที่วัดกับค่าที่เติมเมื่อมีธงรองรับ แยกศูนย์จริงของฝนและ hotspot ออกจาก missing
- ตรวจ annual/weekly Fourier เทียบกับ phase ของ `doy_sin/cos` และ `dow_sin/cos` เดิม โดยใช้สูตร upstream หรือ `atan2(sin, cos)` ที่ตรวจแล้ว ยืนยันวันเปลี่ยนปีและวันอธิกสุรทิน ตรวจ sin และ cos ของ kθ ให้ครบทั้ง 5 คู่
- ตรวจ 72 spectral columns ตามฟอร์แมต `{source}_fft_{L}d_{metric}` จาก `pm25, wind_speed_avg, rainfall, hotspot_count_20km, co_mean_kgkg, aod550_mean` ด้วย L = 28, 56 วัน เรียง metric เป็น `dominant_period, total_power, high_freq_power_ratio, mid_freq_power_ratio, low_freq_power_ratio, spectral_entropy`
- ตรวจทุกแถวที่อยู่ในช่วงวิเคราะห์ด้วย invariant และคำนวณอิสระเทียบตัวอย่างแบบกำหนด seed ที่ครอบคลุมทุก source × L, รอยต่อ segment, วันขาดหาย และสัญญาณคงที่ ใช้ daily sampling, ลบค่าเฉลี่ย, Hann เพียงครั้งเดียว, one-sided PSD, ตัด DC โดยยึด normalization ของ F9 หากใช้ density ให้คูณ Δf ก่อนรวม power ใช้ tolerance ตามสเกลจริง โดยเฉพาะ CO หน่วย kg/kg ห้ามเหมารวมพลังงานค่าน้อยเป็นศูนย์
- ตรวจ Band จากคาบวัน `[2,7)`, `[7,14)`, `[14,L]` ระวัง floating point ที่ 7 และ 14 วัน ตรวจ dominant period กับ bin ที่มีจริง กรณีพลังงานบวก ผลรวมสาม ratio ≈ 1 และ entropy อยู่ใน [0,1] โดยใช้ `−Σ p log(p) / log(M)`, M คือจำนวน bin นอก DC ทั้งหมด และละเทอม p=0
- แยก `INCOMPLETE_WINDOW` ซึ่งทั้งหกค่าเป็น null ออกจาก `CONSTANT_SIGNAL` ที่ total power เป็น 0 และอีกห้าค่าเป็น null แยกสาเหตุวันไม่ครบ ค่า source หาย และ segment ใหม่ อย่าทิ้งวันที่ไม่มีฝนเพราะ entropy หาย หากเจอ zero power จากสัญญาณไม่คงที่ ให้ระบุเหตุผลและตรวจ upstream
- หลักฐานเรื่อง leakage ต้องมีการทดสอบเปลี่ยนข้อมูลหลัง t แล้วค่าที่คำนวณถึง t คงเดิม หากมีเพียง CSV ให้ทดสอบฟังก์ชันอ้างอิงและเทียบกับค่าที่เก็บ แยก `UPSTREAM_NOT_EXECUTED` ออกจากผลทดสอบที่รันจริง

บันทึกความรุนแรงและขอบเขตผลกระทบของข้อผิดพลาด บล็อกผลที่อาศัยคีย์หรือ label ที่ผิด ข้อมูลอนาคตรั่ว และกลุ่มที่สูตรผิด ทำ phase อิสระที่ปลอดภัยต่อไป โดยห้ามแก้ข้อมูลต้นฉบับ

## 5. Domain 1 — Statistical relationships และ redundancy

### 5.1 สร้างตาราง 207 × 7

สำหรับแต่ละ h สร้างชุดที่มีสิทธิ์ตามวันที่ แล้วใช้ mask และค่า Y ที่มีจริง จึงเลือกค่า X ทีละ feature ที่ finite เก็บ `n_origins, n_label_valid, n_pair_valid, n_used, n_stations` และ `coverage = n_pair_valid / n_label_valid` ถ้าตัวหารเป็นศูนย์ให้ null ห้าม dropna ทั้ง 207 คอลัมน์พร้อมกัน

- คำนวณ Pearson และ Spearman บนแถวเดียวกัน ใช้ average rank เมื่อมี ties จัดอันดับด้วยขนาดความสัมพันธ์แต่เก็บเครื่องหมายไว้เสมอ
- คำนวณ mutual information กับ continuous target ด้วย `mutual_info_regression` หรือเทียบเท่า ระบุ `discrete_features` ตามความหมาย เช่น flag, count, calendar index และ dominant period ที่ได้จาก FFT bin ส่วน power, ratio และ entropy เป็น continuous บันทึกจำนวนค่าที่ซ้ำและกลุ่มที่ข้อมูลไม่พอ ใช้ k = 5 และ seed = 42 เป็นค่าเริ่มต้น ตรวจ k = 3, 10 สำหรับตัวแปรเด่น หากสุ่มเพื่อลดต้นทุนให้รักษาสัดส่วนสถานีและช่วงเวลา บันทึก sample keys และจำนวนจริง รายงาน MI เป็น nats ไม่มีทิศทาง อย่านำสเกลไปเฉลี่ยกับ correlation
- ใช้เกณฑ์เริ่มต้น 100 valid pairs สำหรับ correlation และ 300 สำหรับ MI ปรับผ่าน config ให้ null พร้อม `CONSTANT`, `INSUFFICIENT_DATA` หรือ `NOT_APPLICABLE` เมื่อประเมินไม่ได้ สำหรับมุมลมดิบให้แสดงผลแบบวงกลมหรือความสัมพันธ์ร่วมของ sin/cos กับ Y เช่น multiple R จาก harmonic regression พร้อมจำนวนตัวอย่าง ห้ามจัดอันดับความสัมพันธ์จากองศาดิบเสมือนข้อมูลเส้นตรง
- ทำ pooled และ station-wise แยกกัน สรุป median, IQR, median absolute score, จำนวนสถานีเข้าเกณฑ์ และสัดส่วนเครื่องหมายบวก/ลบ/ใกล้ศูนย์สำหรับ signed measures เท่านั้น แยก within-station Pearson โดยหักค่าเฉลี่ย X และ Y ของสถานีบน paired rows ชุดเดียวกันก่อนรวม ระบุว่าการรวมค่านี้ยังให้น้ำหนักตามจำนวนแถว เปรียบเทียบกับ median รายสถานีเพื่อหาความต่างจากการรวมกลุ่ม
- พิกัดคงที่ให้วิเคราะห์ between-site จากค่าเฉลี่ย PM2.5 บนช่วงร่วม หรือปรับฤดูกาลก่อนเปรียบเทียบ หน่วยตัวอย่างเป็น site กำกับ pooled correlation ที่ถูกถ่วงตามวันไว้ให้ชัด การวิเคราะห์คู่ Fourier ให้รายงานระดับคู่และทดลองนำคู่ออกพร้อมกัน
- รายงาน pooled 1,449 แถวต่อวิธีต่อช่วง แม้บางช่องประเมินไม่ได้ก็เก็บสถานะ สร้างกราฟแยกกลุ่มให้เห็น Day 1–7 พร้อม coverage แยกจากค่า score

### 5.2 ข้อมูลที่เพิ่มเหนือประวัติ PM2.5

ทดสอบตัวแปรภายนอกและ FFT ด้วยชุดควบคุมซ้อนกัน C1 = `pm25, pm25_lag_1, pm25_lag_3, pm25_lag_7, pm25_roll_mean_7d`, C2 = C1 + คู่ฤดูกาล/สัปดาห์เดิม + station effects, C3 = C2 + source เดิมกับ lag, rolling และ diff ที่มีอยู่ของ source นั้น ห้ามใช้ X เองหรือสำเนาที่กำหนด X ได้โดยตรงเป็น control ให้ระบุเหตุผลเมื่อใช้ไม่ได้

สร้าง inner expanding splits ด้วย cutoff ตาม h แล้ว fit โมเดลทำนาย X และ Y จาก Z บน inner train เช่น Ridge พร้อม train-fitted scaling และ one-hot ที่รองรับสถานีใหม่ เก็บ residual เฉพาะช่วงที่โมเดลไม่ได้ใช้ fit คำนวณ `corr(X−X̂, Y−Ŷ)` เทียบ raw บน sample เดียวกัน รายงานจำนวน inner folds และ support หากเป็น binary ใช้ probability residual ตามความเหมาะสม ระบุเป็น out-of-fold residual association ห้ามตีความเป็น causal effect หรือ conditional MI

### 5.3 ความซ้ำซ้อนระหว่างฟีเจอร์

สร้างเมทริกซ์ Pearson, Spearman และจำนวนคู่ valid ขนาด 207 × 207 กับตาราง long form 21,321 คู่ไม่รวมแนวทแยง นับตัวแปรคงที่/ใช้ไม่ได้ด้วยสถานะ กำหนดระยะ `1−|rho|` สำหรับกลุ่มที่ตีความได้ ใช้ complete linkage ที่ระยะ 0.10 และ 0.05 ตรวจทุกคู่ใน cluster และจำนวนตัวอย่าง แยกคอลัมน์ที่ correlation ไม่ครบก่อน cluster พร้อมบันทึกสาเหตุ ห้ามแทน null เป็นศูนย์

แยกความสัมพันธ์จากสูตร เช่น `year/year_index`, min/max/range, log1p, flag, กลุ่ม harmonic และผลรวมสาม power ratios ออกจากความสัมพันธ์เชิงสถิติ ตรวจ FFT power เทียบ rolling std และ 28d เทียบ 56d สร้าง candidate representatives พร้อมเหตุผล ห้ามตัดฟีเจอร์โดยดู correlation เพียงค่าเดียว

## 6. Domain 2 — Temporal relationships

1. ใช้ raw dynamic series เป็นหลัก แยกพิกัดและปฏิทินออก ใช้ sin/cos สำหรับทิศลม ตัดอนุกรมที่วันขาดหรือแหล่งข้อมูลหายเป็น contiguous runs ตามตัวแปรและ segment ห้ามสร้าง lag ซ้ำทุก engineered feature
2. คำนวณ ACF/PACF ราย run ถึง 90 วันเมื่อมีข้อมูลเพียงพอ เลือก PACF method และบันทึกเช่น `ywm` จำกัด lag ตามความยาวข้อมูลและ estimator ใช้ 365 วันเฉพาะ run ที่รองรับ สรุปในสถานีก่อนข้ามสถานี แสดงจำนวน run และสถานีที่แต่ละ lag ใช้ได้
3. สร้าง lag–horizon table จาก `X(s,t−k)` เทียบ `Y(s,t+h)` สำหรับ k = 0…30 และ h = 1…7 ใช้ exact date alignment คงวันกลางไว้ ตรวจขอบเขตเวลาและ segment รายงาน Pearson, Spearman และ lagged MI ตามงบ เพิ่ม `separation_days = k+h` และแสดงผลตามระยะห่างจริง อย่านับช่องที่มีระยะเท่ากันเป็นหลักฐานอิสระ
4. ทำซ้ำกับ anomaly ที่หักค่าเฉลี่ยรายเดือนต่อสถานี โดย fit จาก train เท่านั้น ใช้เดือนของวันจริงของ X และ Y แยกกัน กำหนด fallback จาก train เมื่อข้อมูลสถานีน้อย ในโหมดขยายให้ prewhiten คู่ที่เลือกด้วยโมเดล AR ที่ fit กับ X แล้วใช้ filter เดียวกันกับ Y เก็บผลก่อนและหลัง
5. รายงานความครอบคลุมของ lookback 7, 14, 28, 30, 56, 60, 90, 180 วัน แยก strict history, mask-aware history, label ราย h และครบ 7 วัน รายงานจำนวนสถานีที่หลุดจากแต่ละขนาด ใช้ผลเสนอ context candidates และตรวจด้วย validation อีกครั้ง

## 7. Domain 3 — Frequency relationships

แยกงานค้นหารอบของสัญญาณดิบออกจากงานประเมินฟีเจอร์ FFT ที่เก็บมาแล้ว

**สัญญาณดิบ** สำหรับ 6 sources หลักและตัวแปรอากาศที่รองรับ คำนวณ Welch PSD อัตรา 1 ตัวอย่างต่อวันบน run ต่อเนื่อง เปรียบเทียบ raw กับ anomaly สำหรับ CSD และ magnitude-squared coherence จับคู่แต่ละ source กับ PM2.5 ที่สถานีและวันเดียวกัน ตัดคู่ PM2.5 กับตัวเองออก ห้ามทำ FFT ข้ามสถานี ห้ามนำ 72 summaries ไปทำ FFT ซ้ำเป็นค่าเริ่มต้น

- ใช้ periodic Hann, detrend constant, nperseg = 112 วัน, overlap 50% เป็นค่าเริ่มต้นสำหรับคาบสั้น กำหนด nfft = nperseg รายงาน Δf และจำนวน subwindows จริง ป้องกัน library ลด nperseg อัตโนมัติโดยไม่บันทึก
- ต้องมีหลาย subwindows ที่ใช้ร่วมกัน ค่าตั้งต้นอย่างน้อย 4 ช่วงต่อคู่สำหรับ coherence กำกับว่า overlap ทำให้ช่วงเหล่านี้ไม่อิสระ ห้ามใช้ค่า coherence จาก segment เดียว ถ้า power ของฝ่ายใดเป็นศูนย์ให้ null คำนวณ `|Pxy|² / (Pxx Pyy)` จาก spectra ที่เฉลี่ยด้วยกติกาเดียวกัน เก็บ complex CSD เป็น real/imaginary
- รายงาน band summary พร้อมช่วงและจำนวน bins สำหรับคาบ 2–<7, 7–<14 และ ≥14 วันในขอบเขตที่แยกได้จริง ใช้ nperseg ระยะยาว เช่น 730 วัน เมื่อตรวจคาบรายปีและมีข้อมูลหลายรอบ หากไม่พอให้บันทึก `INSUFFICIENT_RESOLUTION` หรือ `INSUFFICIENT_SEGMENTS` ห้ามอ้างคาบปีจาก FFT 28/56 วัน หรือใช้ zero-padding เป็นหลักฐานความละเอียดเพิ่ม
- สรุปตามสถานีแล้วรายงาน median/IQR ข้ามสถานี ห้ามตีความความถี่ร่วมว่าแสดงทิศทางหรือการเคลื่อนที่ของฝุ่น

**ฟีเจอร์ FFT ที่มีอยู่** วิเคราะห์ทั้ง 72 ตัวกับ Y และทำการวิเคราะห์รองกับ `Y−pm25(t)` และ absolute error จาก persistence หรือ baseline ที่ทำนายนอกชุด fit เท่านั้น ตรวจการเปลี่ยนแปลงตาม h และแยกกรณี missing จากหน้าต่างขาดกับกรณีสัญญาณคงที่ ห้ามส่งเป้าหมายรองกลับเข้า X

## 8. Domain 4 — Spatial relationships

1. สร้าง node registry จากพิกัดและช่วงใช้งานจริงใน train ตรวจการย้ายจุดตรวจและการเปิดสถานีใหม่ อย่าบังคับให้จำนวน node เท่ากับ 105 ทุก fold ใช้พิกัดที่ทราบ ณ วันนั้นเท่านั้น เก็บ node order ให้คงที่ในแต่ละ fold
2. คำนวณ Haversine distance หน่วยกิโลเมตรและ bearing ตรวจ diagonal และ symmetry ของระยะทาง จับคู่ PM2.5 ระหว่าง node ด้วยปฏิทินเดียวกัน คำนวณ Pearson/Spearman ทั้ง raw และ anomaly พร้อมจำนวนวันซ้อนทับ ค่าเริ่มต้น 365 วันต่อคู่ หากไม่ถึงเกณฑ์ให้เป็น unknown แยกจากความสัมพันธ์ศูนย์ แสดงกราฟ correlation ตามระยะทางพร้อมจำนวนคู่ในแต่ละช่วง
3. คำนวณ `corr(PM_i(t), PM_j(t+k))` สำหรับ k = 1…7 โดยทั้งสองวันต้องอยู่ใน train ของ fold เดียวกัน ระบุทิศ i→j และจำนวนคู่ valid ทดสอบเสริมว่าความสัมพันธ์คงอยู่หลังควบคุมประวัติปลายทางหรือไม่ ห้ามสรุปการพัดพาจาก correlation เพียงอย่างเดียว
4. สร้าง candidates แบบ self-loop, KNN (k = 3, 5, 10 ตามจำนวน node), ระยะทาง (25, 50, 100, 200 กม.), correlation และ anomaly correlation (เกณฑ์บวก 0.3, 0.5, 0.7) ใช้เฉพาะหลักฐานภายใน train สร้างกราฟ coherence แยก band เฉพาะคู่ที่ผ่านเกณฑ์ข้อ 7 กำหนด tie-breaking, normalization และนโยบาย isolated nodes ให้ชัด
5. สำหรับกราฟตามลม ให้ตรวจหน่วยและทิศที่แหล่งข้อมูลนิยาม ถ้าเป็นทิศลมพัดมาให้แปลง `wind_to = (wind_from + 180) mod 360` ใช้ `exp(−(distance/σ)²) × max(0,cos(bearing−wind_to))` เป็นสมมติฐานน้ำหนัก i→j แปลงมุมเป็นเรเดียนก่อน cos ระบุ σ ผ่าน config เป็นกิโลเมตร ใช้เฉพาะลมที่ทราบ ณ t ถ้าลมหายหรือทิศไม่น่าเชื่อถือให้ mask edge
6. ส่งออก `node_registry`, `edge_index`, `edge_weight`, `node_mask`, `edge_mask`, ช่วง train และ graph metadata ใช้ sparse edges หรือฟังก์ชันคำนวณน้ำหนักรายวัน บันทึกจำนวน node, ความหนาแน่น, isolated nodes และ connected components โหมดขยายให้เพิ่ม Moran’s I โดยระบุ spatial weights และ subset node ที่มีข้อมูลในวันนั้น

แยกเพียงการวิเคราะห์ข้ามสถานีออกจากการใช้ข้อมูลเพื่อนบ้านเป็น input กลุ่มทดลอง A, B, C, D, H และ M ด้านล่างใช้เฉพาะสถานีตนเองในการทำนายแต่ละตัวอย่าง การใช้ graph เป็น input ต้องเป็นการทดลอง spatial แยกต่างหากพร้อม self-loop baseline

## 9. ตรวจความเสถียรและปฏิสัมพันธ์ข้ามกลุ่ม

- แบ่งตามสถานี ปี เดือน ฤดูกาลของ origin เมื่อมีนิยามที่ตรวจสอบได้ และ h เปรียบเทียบซ้ำในสถานีที่มีข้อมูลร่วมกันทุกช่วง หากไม่มีนิยามฤดูหรือภูมิภาคที่เชื่อถือได้ให้ใช้เดือนและสถานี
- แบ่งระดับ PM2.5 ที่ t ด้วย Q25, Q75, Q90 จาก train เท่านั้น ขอบ bin ไม่ทับซ้อน รวมขอบที่ซ้ำ รายงาน threshold และ support จริง แยกการวิเคราะห์วันฝุ่นสูงตาม Y เพื่อประเมิน error ย้อนหลังออกจากการกำหนด regime สำหรับ prediction
- รายงาน Spearman rank agreement, median/IQR, sign consistency และ Jaccard overlap ของ top 10 และ 20 บนรายชื่อที่วัดได้ร่วมกัน แยกตามวิธีและ h ห้ามรวมค่า MI กับค่าสหสัมพันธ์เป็นคะแนนเดียว
- ตั้งคู่ล่วงหน้า เช่น อุณหภูมิ × ความชื้น, ความชื้น × ฝน, ลม × hotspot 20 km, hotspot 2 × 20 km, AOD × ความชื้น, AOD × CO, PM2.5 × ฝน, PM2.5 × ลม และ PM2.5 × spectral entropy ใช้ quantile bins จาก train เริ่มที่ 5 ระดับ แยก zero bin สำหรับฝนและ hotspot ใช้ 8 sectors สำหรับทิศลม
- แสดง mean, median, IQR ของ Y พร้อมจำนวนแถวและสถานีต่อ cell ระบุ sparse cell เมื่อ n < 100 หรือมีสถานีน้อยมาก อธิบายเป็น conditional patterns เท่านั้น หากทดสอบ interaction เชิงทำนาย ให้เปรียบเทียบโมเดล additive กับโมเดลที่เปิด interaction บนตัวอย่างเดียวกัน อาจเสริม 2D ALE หรือ SHAP interaction สำหรับคู่ที่ระบุไว้

## 10. Domain 5 — Predictive utility

### 10.1 โมเดลและจุดเปรียบเทียบ

- **Persistence** ทำนายทุก h ด้วย `pm25(s,t)` หากค่านี้หายให้ระบุว่าไม่มีคำทำนาย ห้ามดึงข้อมูลอนาคต หากทดลองใช้ค่าล่าสุดให้ตั้งชื่อแยกและจำกัดอายุ
- **Global LightGBM** ใช้ direct forecasting แยก estimator ต่อ fold × h × feature set รวมตัวอย่างทุกสถานีหลังตรวจ boundary แล้ว ใช้ missing-native กับ NaN และรักษาศูนย์จริงไว้ ใช้ parameter budget เดียวกัน บันทึก objective, hyperparameters, seed, จำนวนรอบ, เวลา fit และเวลา predict ทั้งหมด ถ้าใช้ early stopping ให้เลือกจำนวนรอบจาก inner time split แล้ว refit outer train
- **GRU เสริม** ใช้หน้าต่างต่อเนื่องใน series/segment เดียวกัน รูป `[batch,L,channels]` และผล `[batch,7]` แยก input mask จาก target mask ใช้ scaling ที่ fit จาก train และ masked loss ที่หารด้วยจำนวน label valid ห้ามส่ง hidden state ข้ามตัวอย่าง เปรียบเทียบ raw sequence กับ raw + Fourier/FFT บน context และเวลาออกพยากรณ์เดียวกัน ระบุความยาวประวัติจริงรวมช่วงที่ใช้สร้าง FFT

### 10.2 ชุดทดลองที่กำหนดล่วงหน้า

ให้ O คือ 125 ตัวเดิม, F คือ 10 Fourier calendar, S คือ 72 spectral, P คือ 12 spectral ของ PM2.5 เลือกตามชื่อจาก manifest ใช้ลำดับเดิมเสมอ ชุดเดียวกัน ต่างรหัส ให้ fit ครั้งเดียวเมื่อ fold, h, sample keys, preprocessing, seed และ hyperparameters ตรงกัน

| รหัส | สมาชิก | จำนวน | ใช้ตอบคำถาม |
|---|---|---:|---|
| A00 | O | 125 | baseline ของฟีเจอร์เดิม |
| A01 | O + F | 135 | เพิ่มปฏิทินลำดับสูง |
| A02 | O + P | 137 | FFT ของฝุ่นอย่างเดียว |
| A03 | O + F + P | 147 | FFT ของฝุ่นเมื่อมีปฏิทินแล้ว |
| A04 | O + S | 197 | FFT ทุกแหล่งโดยไม่มี F เพิ่ม |
| A05 | O + F + S | 207 | ทั้งหมด |
| B00 และ B07 | A01 และ A05 ตามลำดับ | 135 / 207 | จุดอ้างอิง |
| B01–B06 | A01 + FFT ของ source เดียว ตามลำดับข้อ 4 | 147 ต่อชุด | ประโยชน์แยก PM2.5, ลม, ฝน, hotspot 20 km, CO, AOD |
| C00 และ C03 | A01 และ A05 ตามลำดับ | 135 / 207 | จุดอ้างอิง |
| C01 และ C02 | A01 + FFT เฉพาะ 28 หรือ 56 วัน | 171 ต่อชุด | หน้าต่างที่ใช้ |
| D_G01–D_G13 | A05 ลบทั้ง family ทีละกลุ่มแล้ว retrain | 207 ลบขนาดกลุ่ม | ประโยชน์เมื่อมีตัวแปรอื่นครบ |

สำหรับ D ให้นำทุกอนุพันธ์ของกลุ่มออก รวมถึง sin/cos, lag, rolling, flags และ FFT ที่เกี่ยวข้อง ห้ามแทนฟีเจอร์ที่นำออกด้วยศูนย์ เมื่อถอด G01 ให้คง Y สำหรับคำนวณ loss และเก็บ persistence ไว้เป็น benchmark แยก ห้ามใช้ PM2.5 เป็น input หรือเส้นทางลัดผ่าน preprocessing อีก

### 10.3 สองการทดลองที่ช่วยแยกคำอธิบายของผล FFT

การเทียบ A01 กับ A05 รวมทั้งผลจากการใช้สถิติความถี่และการมองย้อนหลังไกลขึ้น ตรวจคำอธิบายทางเลือกด้วยฟีเจอร์ชั่วคราวในหน่วยความจำ ห้ามเพิ่มลง CSV หรือ manifest ของ v2

| รหัส | ออกแบบให้ควบคุมอะไร | จำนวน input ชั่วคราวรวม |
|---|---|---:|
| H00 | A01 + mean, std (ddof=0), min, max, OLS slope ต่อวัน จาก 6 sources × 2 windows เดียวกับ FFT | 195 |
| H01 | A05 + 60 ตัวเดียวกับ H00 | 267 |
| M00 | A01 + 2 flags ต่อ source/window สำหรับหน้าต่างครบและสัญญาณคงที่ | 159 |
| M01 | A05 + 24 flags เดียวกับ M00 | 231 |

ใช้ข้อมูลวันเดียวกันถึง t ทั้งสองฝั่ง H และ M กำหนด H ทั้ง 5 ค่าเป็น null เมื่อ window ไม่ครบ สำหรับ M ใช้ `(valid,constant)` เท่ากับ `(0,0)` เมื่อไม่ครบ, `(1,1)` เมื่อครบและคงที่, `(1,0)` เมื่อครบและแปรผัน คำนวณจากประวัติ source เท่านั้น

- H00 เทียบ H01 บอกว่า FFT ให้ประโยชน์เหนือสถิติโดเมนเวลาที่เห็นประวัติเท่ากันหรือไม่ บันทึกเมื่อสถิติใดซ้ำกันจริง
- M00 เทียบ M01 ช่วยตรวจว่าโมเดลอาศัยช่วงที่มีข้อมูลพอคำนวณหรืออาศัยค่าของ FFT ทำ sensitivity บนตัวอย่างที่มีประวัติตรงกันและ FFT นิยามได้เมื่อมีข้อมูลเพียงพอ ระบุความเอนเอียงจากการตัดช่วงค่าคงที่ออก
- ถ้า A05 ดีกว่า A01 แต่ H01 ไม่ดีกว่า H00 ให้รายงานว่าหลักฐานยังแยกประโยชน์เฉพาะของความถี่ออกจากสถิติประวัติยาวไม่ได้ ห้ามอ้างว่า FFT ช่วยทุกสถานี

### 10.4 ตรวจแผนการเทรนก่อนเริ่ม

เมื่อใช้ JSON ให้รวมรายชื่อจาก `include_union` แล้วลบ union ใน `exclude_union` ตัดซ้ำและเรียงตาม manifest จากนั้นค่อยสร้าง `extra` ที่ระบุ เปรียบเทียบจำนวนก่อนและหลังเพิ่มกับ `expected_csv_features` และ `expected_design_features` ตรวจว่า B00 = C00 = A01, B01 = A03 และ B07 = C03 = A05 ได้รายชื่อเหมือนกันทุกตัว

ภายใต้การตั้งค่าเดียวกันทั้ง 35 รหัสจะเหลือ 30 ชุด input ที่แตกต่างกัน คิดเป็น 840 LightGBM fits สำหรับ full และ 280 fits สำหรับ standard (10 ชุด × 4 folds × 7 horizons) ก่อนนับ tuning หรือการรันซ้ำ หากสร้างหลายชุดด้วยกฎเดียวกันให้แยกผลตามชื่อการทดลอง แต่ reuse เฉพาะโมเดลที่ตรวจแล้วว่าใช้ข้อมูลและพารามิเตอร์ตรงกัน คำนวณจำนวนงานจริงจาก plan และรองรับการเริ่มรันต่อ

### 10.5 กติกาเปรียบเทียบและการตัดสินใจ

1. เก็บ prediction ยาวหนึ่งแถวต่อ `(fold, model, experiment, series_id, origin_date, h, target_date)` พร้อม station, segment, y_true, y_pred, eligibility และเหตุผลเมื่อขาด ตรวจ unique key และ y_true เท่ากันก่อน join ใช้ training keys เดียวกันภายใน ablation เมื่อต่างกันให้แสดง diff และทำ matched-train sensitivity
2. รายงานผลหลักบน common validation keys ของแต่ละคู่ สำหรับ 2×2 ต้องใช้ intersection ของ A00, A01, A04, A05 ทั้งสี่ชุด ใช้ชุดเดียวกันเมื่อแสดงแถวเปรียบเทียบร่วม persistence แสดง native coverage และจำนวนที่หายไปด้วย ใช้คีย์การเปรียบเทียบเดียวกันตลอดหนึ่ง contrast ห้ามลบ MAE คนละประชากร
3. กำหนด error = ŷ−y ค่า micro MAE เฉลี่ย |error| ทุกแถว ค่า macro MAE คำนวณ MAE ภายในสถานีก่อนแล้วเฉลี่ยแต่ละสถานีเท่ากัน รายงาน RMSE, bias, skill = 1−MAE(model)/MAE(persistence) บนชุดตรงกัน ตัวหารศูนย์ให้ null ระบุหน่วย PM2.5 จาก metadata และแยกสถานี/ปี/ฤดู/ระดับฝุ่น/ระยะพยากรณ์
4. ใช้ **macro MAE ต่อ fold และ h** เป็นตัวชี้วัดหลัก ค่า overall เฉลี่ยเท่า ๆ กันทั้ง 4 folds × 7 horizons ถ้าขาด fold หรือ h ให้ระบุ partial พร้อมจำนวนที่มีจริง รายงานผลแยก Day 1–7 เสมอ
5. ใช้เครื่องหมายเดียวทั้งรายงาน `gain = MAE(reference) − MAE(candidate)` ค่าบวกหมายถึง candidate แม่นขึ้น รายงาน A00→A05 ก่อน จากนั้น A00→A01, A00→A04, A01→A05, A04→A05, H00→H01 และ M00→M01 สำหรับ D ใช้ชุดที่ถอดกลุ่มเป็น reference และ A05 เป็น candidate
6. ทดสอบการใช้ร่วมกันด้วย `(MAE_A01−MAE_A05)−(MAE_A00−MAE_A04)` บนสี่ชุดที่จับคู่แล้ว ค่าบวกหมายถึงประโยชน์ของ FFT สูงขึ้นเมื่อมี F ค่านี้อธิบายความต่างของ performance ภายใต้โมเดลที่ใช้
7. ทำ paired moving-block bootstrap บน **วันออกพยากรณ์ภายในแต่ละ fold** ค่าเริ่มต้นบล็อก 28 วัน, 500 รอบ, 95% percentile interval โหมดขยายตรวจ 14/56 วันด้วย เลือกบล็อกวันต่อเนื่องแบบใส่คืน ใช้วันเดียวกันทุกสถานี ทุก h และทุกโมเดลที่เทียบ เก็บวันที่ถูกสุ่มซ้ำตามน้ำหนัก คำนวณ macro ใหม่ทุกครั้ง ห้ามต่อ block ข้าม fold ระบุว่าช่วงนี้วัดความแปรปรวนของชุดประเมินเมื่อโมเดลที่ fit ไว้คงที่
8. รายงานความสม่ำเสมอของผลในแต่ละ fold และจำนวนสถานีที่ดีขึ้น ห้ามเลือกเฉพาะ h ที่ดูดี หากช่วงคร่อมศูนย์ให้ระบุว่ายังไม่ชัดเจน แยก exploratory comparisons ออกจากคำถามหลัก หากทดสอบสมมติฐานจำนวนมากให้ระบุ family, วิธีรองรับ dependence และการควบคุม FDR ห้ามใช้ p-value แบบสมมติ station-day เป็นอิสระ
9. ทำ TreeSHAP บน validation ของ A05 แยก h ตามตัวอย่างที่กำหนด seed ใช้ train background เมื่อจำเป็น ระบุ mode ตรวจ additivity แยก `mean(sum(abs(phi_j)))` ออกจาก `mean(abs(sum(phi_j)))` ต่อกลุ่ม ใช้ block permutation ภายในสถานีแบบรักษากลุ่มอนุพันธ์เป็นตัวเสริม อธิบายข้อจำกัดของการรบกวน lag และ rolling เก็บหลักฐาน attribution แยกจากผลที่ retrain จริง ห้ามแปลง gain ของทั้งกลุ่มเป็น gain รายฟีเจอร์

## 11. สิ่งที่ต้องสร้างเพื่อใช้งานซ้ำ

ออกแบบ package เช่น `pm25_relationship` มี typed config, loader, registry, split, validation, statistics, temporal, spectral, spatial, stability, experiments, evaluation, reporting และ tests แยกหน้าที่ ใช้โครงสร้างเดิมถ้ามีอยู่แล้ว ให้ notebook เรียก API เดียวกับ CLI

### 11.1 คำสั่งและลำดับรัน

ให้รองรับคำสั่งเทียบเท่าด้านล่าง ปรับ path ให้ตรงกับ repository แล้วเขียนคำสั่งที่ทดสอบจริงลง README หากไม่มี JSON แนบให้ละ flag `--contract` ได้

```bash
python -m pm25_relationship inspect --config configs/pm25.yaml --contract pm25_analysis_contract.json
python -m pytest -q
python -m pm25_relationship run --config configs/pm25.yaml --profile quick
python -m pm25_relationship run --config configs/pm25.yaml --profile standard --resume
python -m pm25_relationship run --config configs/pm25.yaml --profile full --resume
python -m pm25_relationship report --run-dir "artifacts/pm25_relationship/<run_id>"
```

เพิ่ม `--data`, `--manifest`, `--output-dir`, `--phases`, `--folds`, `--horizons`, `--seed`, `--workers`, `--budget-minutes`, `--synthetic` และการรันต่อจาก checkpoint ผ่าน config หรือ CLI แทน `<run_id>` ด้วยค่าจริงในคำสั่งส่งมอบ แสดงผลประมาณจำนวน fits, เวลา และหน่วยความจำจาก pilot ก่อนขยายงาน

| Profile | ขอบเขต |
|---|---|
| quick | ตรวจ schema, masks, sanity checks, pooled scores และตัวอย่างจากทั้ง 5 domains รัน persistence, A00, A05 บนชุดย่อยที่ทำซ้ำได้ใน F1 ที่ h = 1, 7 แสดงป้าย smoke test |
| standard | ทำการวิเคราะห์ทั้งห้า domains ตามข้อ 4–10 รวม pooled ทุกคู่, station-wise Pearson/Spearman, MI ตามงบ, A00–A05, H00/H01, M00/M01, persistence ครบ 4 folds × 7 horizons และรายงาน paired CI ใช้ TreeSHAP ตัวอย่างหาก dependency พร้อม |
| full | ขยาย standard ด้วย B, C, D ทุกกลุ่ม, MI รายสถานีตามเกณฑ์, sensitivity analyses, prewhitening, Moran’s I และ explainability ฉบับเต็ม เปิด GRU หรือวิธีที่ใช้ GPU ด้วย config แยก |

เริ่มด้วย tests และ quick เสมอ เมื่อผ่านแล้วเดินหน้า standard ด้วยทรัพยากรที่มี รัน full เมื่อเปิดใช้และงบเพียงพอ หากเวลาไม่พอให้บันทึกผลที่ตรวจแล้วเป็นราย fold/h พร้อมคำสั่ง resume และรายการที่ยังขาด โปรไฟล์เล็กต้องไม่ถูกรายงานว่าเป็นผลเต็ม ค่าตัวเลขที่กำหนดเป็นค่าเริ่มต้นของการทดลอง บันทึกการ override และเหตุผลก่อนรัน

หลีกเลี่ยงโหลด CSV ซ้ำทุกคู่ ใช้ column projection, batched computation, local Parquet cache และเลือก parallelism ระดับเดียวเพื่อไม่ให้ CPU ถูกใช้งานซ้อน เก็บ cache key จาก source fingerprint, schema, resolved config, code version, fold cutoff, sample keys, feature list, estimator และ seed ใช้ cache ข้าม profile ได้เมื่ออินพุตและวิธีตรงทั้งหมดเท่านั้น ห้าม cache หรือ export ค่า holdout ลงชุดทำงานวิเคราะห์

### 11.2 ไฟล์ที่ต้องส่งมอบในแต่ละ run

| ไฟล์หรือโฟลเดอร์ | ข้อกำหนด |
|---|---|
| `run_manifest.json`, `resolved_config.yaml` | data mode, input hashes, commit, package versions, seed, เวลา, จำนวนตัวอย่าง, สถานะราย phase, paths และ checksums |
| `audit/` | สรุป schema และ validation, registry, lineage, split audit, coverage, missingness, invalid windows, availability และข้อจำกัดที่ยังยืนยันไม่ได้ |
| `statistical/` | feature_target, station_feature_target, within_station, between_station, residual_relationship, correlation matrices, pair counts และ clusters |
| `temporal/` | ACF, PACF, lag_horizon, separation, anomaly และ lookback_coverage |
| `frequency/` | PSD, CSD, band_coherence, spectrum support และผลความสัมพันธ์กับการเปลี่ยนแปลงฝุ่นและ baseline error |
| `spatial/` | node_registry, distance, overlap, station relationships, graph candidates แยก fold และ masks |
| `stability/` | รายปี ฤดูกาล สถานี regime, ranking stability, interaction cells และ counts |
| `predictive/` | resolved feature sets, out-of-fold predictions, eligibility, matched comparisons, per-fold/h metrics, intervals, ablations, SHAP และ runtime |
| `evidence/feature_evidence_matrix.parquet` | อย่างน้อย 207 × 7 แถวใน EDA หลัก สำหรับแต่ละ feature และ h เก็บ association, support, stability, lineage, redundancy, attribution, availability และ links ไปยังผลระดับกลุ่ม |
| `evidence/group_evidence.parquet` | ระดับ family/representation/experiment, h, model, สถานีหรือ scope, reference, candidate, gain, interval และจำนวน fold |
| `evidence/recommended_feature_sets.json` | รายชื่อจริงตาม architecture และ h พร้อมเหตุผล แหล่งหลักฐาน และสถานะการตรวจสอบ |
| `reports/horizon_summary.csv` | หนึ่งแถวต่อ Day 1–7 พร้อม paired error, gain, CI, coverage, model scope และ status |
| `reports/`, `figures/` | รายงานวิธีวิจัยและผลภาษาไทย Markdown + HTML, สรุปสำหรับสไลด์, รูป SVG หรือ PNG 300 DPI และข้อมูลประกอบ |

ใน `horizon_summary.csv` ให้มีอย่างน้อย `horizon, status, n_folds, n_stations, n_keys, coverage, mae_persistence, mae_A00, mae_A01, mae_A04, mae_A05, gain_A00_A05, ci_low, ci_high, gain_A01_A05, gain_H00_H01, gain_M00_M01` พร้อมรหัส sample set ของแต่ละ contrast หาก H หรือ M ใช้คนละ intersection ให้รายงานจำนวนและ coverage ของคู่นั้นแยกออกมา แสดง CI ของทุก contrast ในตาราง long form

ทุกตารางเชื่อมกับ `run_id` และระบุช่วงเวลา fold, scope, feature/กลุ่ม, h, lag, score, n และสถานะตามที่ใช้ ค่า undefined เป็น null พร้อมสาเหตุ ตั้งชื่อผลจริงกับ fixture คนละชุด รายงานต้องสร้างจาก output จริง กำกับปี หน่วย ตัวหาร และจำนวนสถานีบนกราฟ ใช้ heatmap 207 × 7 แบบแบ่งหน้าแยกกลุ่ม มีกราฟ pooled เทียบ within, lag–horizon, coherence พร้อมจำนวนช่วง, distance–correlation, เสถียรภาพข้ามปี และ gain พร้อม CI ราย horizon

แยกข้อสรุปของแต่ละ architecture ดังนี้

- Tree-based ใช้ผล ablation และตัวเลือก full/reduced ที่เทียบจริง แยกสิ่งที่ทดสอบกับ LightGBM ออกจากสิ่งที่เสนอสำหรับ XGBoost หรือ CatBoost
- GRU/LSTM/TCN/TFT/Transformer และ Mamba ส่งชื่อ channels, ลำดับเวลา, context, static variables และ masks โดยแยก raw กับ engineered
- TSFM แยก target history, past covariates, known future calendar และ static ตามความสามารถที่ตรวจสอบได้ของ checkpoint ห้ามให้ observed weather อนาคต และระบุความไม่แน่ใจเรื่อง pretraining overlap
- GNN ระบุ tensor layout, node order, availability masks และ train-only graph key การประกอบ graph สำเร็จยังไม่ยืนยันว่า GNN แม่นขึ้น
- Aurora ใช้ข้อมูลสถานีเป็น ground truth หรือสำหรับงานแก้ bias เมื่อมี gridded forecast ที่ออกทันเวลา ถ้ายังไม่มีให้บอกสิ่งที่ขาด ห้ามใช้ CSV สถานีเป็น atmospheric grid โดยตรง

กำกับข้อเสนอแต่ละชุดเป็น `PREDEFINED`, `EXPLORATORY`, `VALIDATED_ON_DEVELOPMENT` หรือ `NOT_TESTED` พร้อม model และขอบเขตหลักฐาน ห้ามประกาศชุดที่ชนะจากคะแนนบนข้อมูลที่ใช้เลือกชุดนั้นแล้วว่าเป็นผลทดสอบอิสระ

## 12. Automated tests และเกณฑ์ตรวจรับ

ใช้ fixtures แบบ deterministic มีอย่างน้อยสองสถานี หลายไซต์และหลาย segment มีวันขาด วันที่ซ้ำ ค่า null ค่าศูนย์จริง ปฏิทินข้ามปีและปีอธิกสุรทิน แยก fixture ขนาดเล็กสำหรับคณิตศาสตร์จาก fixture ครบ 260 คอลัมน์สำหรับ integration tests ทดสอบผลที่คาดและความผิดที่ต้องตรวจพบอย่างน้อยตามกลุ่มต่อไปนี้

| กลุ่มทดสอบ | สิ่งที่ต้อง assert |
|---|---|
| Schema | whitelist 207, non-input 53, 13 families ไม่ทับกัน, 10 + 72 ตรงชื่อจริงและไม่มี labels ปะปน จับ schema สลับคอลัมน์ด้วยการเทียบชื่อ |
| Station/time | ไม่มี lag, target, sequence หรือ FFT ข้ามสถานี/segment ที่ห้าม วันที่ขาดไม่ถูกบีบรวม `"False"` ต้องไม่กลายเป็น true ตรวจครบ h = 1…7 |
| Holdout | จำลองแก้ค่า 2025 ทั้งหมดและ label/mask ในปี 2024 ที่ชี้เข้า 2025 แล้วผลวิเคราะห์ split, fitted transforms, graph, feature choices และ metrics ต้องคงเดิม ยกเว้น metadata/hash ของไฟล์และเวลา |
| Fold isolation | เปลี่ยน outer-validation values บน fixture แล้ว train-only artifacts, inner tuning, fitted model และ graph ของ fold นั้นคงเดิม ยอมให้ predictions และ scores ของวันซึ่งเห็นข้อมูลที่เปลี่ยนแปลงแล้วต่างได้ |
| Statistics | คู่ valid ต่างกันเมื่อ missing ต่างกัน, constant ได้ null, within-station กับ pooled ให้ทิศต่างกันบนตัวอย่าง Simpson, discrete mask ของ MI ถูกต้อง และ synthetic nonlinear signal เด่นกว่า shuffled control ตาม tolerance ที่กำหนด |
| Frequency | สัญญาณ sine คาบ 7/14 วันลง band ถูกต้อง ผลรวม ratio ใกล้ 1, คงที่ให้ zero power, ไม่ครบให้ null, ค่าขนาดเล็กของ CO ไม่ถูกปัดเป็นศูนย์ และ coherence หน้าต่างเดียวถูกปฏิเสธ |
| Space | ตรวจระยะทางและ bearing ด้วยจุดอ้างอิง, 359°/1° ใกล้กัน, wind-from กลับ 180° เมื่อจำเป็น, วัน overlap ตรงกัน และ node masks สอดคล้องกับลำดับ edge |
| Experiments | A–D, H, M ได้จำนวนตามข้อ 10 ทดสอบ aliases และการลบ descendants ทุกตัว, sample matching เมื่อ model ขาดบางแถว, micro/macro ต่างกันบนข้อมูลไม่สมดุล, gain มีเครื่องหมายถูกต้อง, bootstrap รักษาวันซ้ำและใช้ทุกสถานีพร้อมกัน |
| Reproduction | สองรันด้วย seed เดียวกันให้ผลตรงใน tolerance, เปลี่ยน config แล้ว cache ที่เกี่ยวข้องถูกยกเลิก, resume ไม่สร้างผลซ้ำ, mocked GCS ต้องไม่มี write/delete/update และไม่มี fixture ปะปนรายงานจริง |

ก่อนปิดงานให้ตรวจไฟล์ที่อ่านกลับได้ครบและรายงานเส้นทางจริง พร้อมแยก `COMPLETED`, `PARTIAL`, `SKIPPED`, `BLOCKED` และ `FAILED` ระบุสาเหตุและผลกระทบของทุกส่วนที่ขาด ห้ามนับงานที่เพียง implement แล้วว่ายืนยันผลบนข้อมูลจริงแล้ว

## 13. แนวทางอ้างอิง

ตรวจรุ่น dependency ที่ใช้จริงและบันทึกเอกสารที่อ้างในรายงาน เช่น

- [Hyndman & Athanasopoulos — Time series cross-validation](https://otexts.com/fpp3/tscv.html) สำหรับลำดับเวลาและ multi-step evaluation
- [scikit-learn — Mutual information regression](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) สำหรับชนิดตัวแปรและการประมาณ MI
- [scikit-learn — Correlated features and permutation importance](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html) สำหรับข้อจำกัดในการตีความ feature importance
- [statsmodels — PACF](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.pacf.html) และ [Penn State — Prewhitening](https://online.stat.psu.edu/stat510/Lesson09) สำหรับการวิเคราะห์ lag
- [SciPy — Periodogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html), [Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) และ [Coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html) สำหรับการวัดสเปกตรัม
- [LightGBM — Missing value handling](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html) และ [SHAP — TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html) สำหรับโมเดลและคำอธิบาย

วันแบ่ง fold, thresholds, จำนวนครั้ง bootstrap และรหัสชุดทดลองเป็นข้อกำหนดของโครงการนี้ อธิบายเป็นตัวเลือกการวิจัยและทดสอบความไวตามความเหมาะสม ห้ามอ้างว่าเอกสารไลบรารีรับรองค่าที่เลือกให้เหมาะกับข้อมูลชุดนี้

## 14. ตอบกลับเจ้าของโครงการเมื่อทำงานเสร็จ

สรุปภาษาไทยโดยเริ่มจากสิ่งที่ยืนยันได้จริง ระบุว่าอ่านข้อมูลใด รัน profile ไหน และตอบคำถามเรื่อง 125 เทียบ 207, ประโยชน์ของ Fourier กับ FFT แยกกัน, ผลเมื่อควบคุมความยาวประวัติ และข้อจำกัดจาก missingness อ้างชื่อไฟล์ผลและขอบเขต fold ทุกครั้ง ถ้ายังไม่มีผลจริง ให้รายงานความพร้อมของระบบและข้อจำกัดแทนข้อสรุปประสิทธิภาพ

แนบรายชื่อโมดูลที่สร้างหรือแก้ คำสั่ง reproducible ที่รันได้จาก root, tests ที่ผ่านและไม่ผ่าน, ตำแหน่งรายงานและตารางหลักฐาน, เวลา/ทรัพยากรที่ใช้, ส่วนที่ยังไม่ได้รัน และคำสั่งทำงานต่อ ยืนยันว่าต้นทาง GCS ไม่ถูกเขียน และไม่ประเมินผลปี 2025 ในงานนี้
