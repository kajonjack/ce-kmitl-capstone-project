# Air4Thai station-day pipeline

ชุดข้อมูล PM2.5 หนึ่งแถวต่อสถานีต่อวันตามเวลาไทย ใช้ `station_id` เป็นรหัสสถานี Air4Thai และ `site_id` เลือกพิกัดตามช่วงเวลาของจุดตรวจ

| ข้อมูล | แหล่ง |
|---|---|
| PM2.5 เป้าหมาย | Excel รายวันของ Air4Thai ที่มากับ repo หลังช่วง Excel ดึง History API รายชั่วโมงแล้วเฉลี่ยรายวัน |
| สภาพอากาศ | Open‑Meteo Historical Weather API รุ่น **ECMWF IFS 9 กม.** |
| AOD550 และ CO | Open‑Meteo CAMS Global |
| จุดความร้อน | NASA FIRMS VIIRS ใช้ไฟล์ย้อนหลังรายปีเมื่อมี และ Area API สำหรับช่วงที่อยู่นอกไฟล์ |

## ตั้งค่าบน VM

    cd /path/to/air4thai-vm-pipeline
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    cp .env.example .env

ใช้ Python 3.10 ขึ้นไป บน GCE ให้ผูก service account ที่มีสิทธิ์อ่าน เขียน และแสดงรายการ object ใน bucket เช่น `roles/storage.objectUser` และกำหนด VM access scope ที่รองรับการเขียน Cloud Storage โปรแกรมใช้ Application Default Credentials ของ VM ตั้งค่าใน `.env` ดังนี้

    PIPELINE_STORE=gs://YOUR-BUCKET/air4thai-v1
    FIRMS_MAP_KEY=YOUR-FIRMS-MAP-KEY

ใช้ prefix แยกสำหรับแต่ละชุดทดลอง ใส่ MAP_KEY สำหรับช่วงที่ดึงจาก FIRMS Area API ถ้าใช้ Open‑Meteo แบบเสียเงินให้ตั้ง `OPEN_METEO_API_KEY` ตามสิทธิ์ของบัญชี ทุกขั้นรองรับโฟลเดอร์ local ผ่าน `--store` [Google Cloud ADC](https://cloud.google.com/docs/authentication/provide-credentials-adc) · [NASA FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/area) · [Open‑Meteo limits](https://open-meteo.com/en/pricing)

ถ้า Air4Thai แจ้ง TLS verification failed ให้เรียก `./scripts/air4thai_ca.sh` แล้วนำ path ที่ได้ไปตั้งเป็น `AIR4THAI_CA_BUNDLE` ใน `.env` สคริปต์ประกอบ CA bundle สำหรับ API นี้จาก trust store เดิมและ certificate chain ของ Let's Encrypt

## ทดสอบที่เครื่อง

    PILOT=./data/smoke
    .venv/bin/python -m pipeline --store "$PILOT" backfill --start 2025-03-15 --end 2025-03-16 --stations 05T 36T
    .venv/bin/python -m pipeline --store "$PILOT" integrate --start 2025-03-15 --end 2025-03-16
    .venv/bin/python -m pipeline --store "$PILOT" clean --start 2025-03-15 --end 2025-03-16
    .venv/bin/python -m unittest discover -s tests -v

`--stations` เปลี่ยนขอบเขตของ partition ทั้งวัน ใช้กับ store หรือ GCS prefix สำหรับทดสอบโดยเฉพาะ

## รันย้อนหลังและรายวัน

เมื่อกำหนด `PIPELINE_STORE=gs://...` คำสั่งจะเขียนผลไปยัง bucket โดยตรง ตัวอย่างนี้ดึงหนึ่งเดือนแล้วรวมและตรวจคุณภาพ ใช้ช่วงสั้นก่อนรันหลายปี และปรับ `--chunk-days` หรือ `--batch-size` ตามโควตา หากชนโควตาให้รันช่วงเดิมเมื่อโควตากลับมา ระบบข้าม partition ต้นทางที่เขียนสำเร็จแล้ว ส่วน `--force` ใช้ดึงใหม่

    .venv/bin/python -m pipeline backfill --start 2025-01-01 --end 2025-01-31
    .venv/bin/python -m pipeline integrate --start 2025-01-01 --end 2025-01-31
    .venv/bin/python -m pipeline clean --start 2025-01-01 --end 2025-01-31

`--sources` เลือกดึงเฉพาะบางแหล่งได้จาก `air4thai weather cams firms` การดึงรายวันเริ่มจากเมื่อวานตามเวลาไทยและเขียนทับ partition ของวันนั้นเพื่อรับข้อมูลที่อัปเดตภายหลัง เรียกสคริปต์นี้จากตัวตั้งเวลาบน VM หรือส่งวันที่เป็น argument เพื่อรันวันเก่าใหม่

    ./scripts/run_daily.sh
    ./scripts/run_daily.sh 2026-12-07

ผลลัพธ์ต่อวันอยู่ที่ `raw/<source>/<YYYY>/<YYYY-MM-DD>.csv`, `integrate/<YYYY>/<YYYY-MM-DD>.csv` และ `clean/<YYYY>/<YYYY-MM-DD>.csv` ตามลำดับ ตารางเป้าหมายมีคีย์ `station_id + date` และจับคู่ตัวแปรด้วย `station_id + site_id + date` การเขียน GCS ใช้ generation precondition ป้องกันการเขียนทับ object ที่เปลี่ยนตั้งแต่ตอนอ่าน generation

## ที่มาและกรณีข้อมูลขาด

- Excel ใน repo ครอบคลุมปี 2017 ถึง 30 มิ.ย. 2026 โปรแกรมสร้างตารางจากสมุดงานและตารางจับคู่ตามต้องการ วันที่ **29 และ 30 มิ.ย. 2021** มีค่าเป้าหมายว่างทุกสถานี และเก็บแถวซ้ำเดิมไว้ใน `air4thai_data/derived/pm25_source_conflicts.csv` เมื่อเพิ่ม Excel ให้รัน `.venv/bin/python air4thai_data/map_stations.py` เพื่ออัปเดต mapping ก่อน [Air4Thai History](https://air4thai.pcd.go.th/webV3/#/History)
- หลังช่วง Excel ค่าเป้าหมายมาจากการเฉลี่ย PM2.5 รายชั่วโมงของ Air4Thai ตามวันไทย ค่าที่ลงเวลา 00:00 เป็นชั่วโมงสิ้นสุดของวันก่อน เก็บจำนวนชั่วโมงและใช้เกณฑ์ขั้นต่ำ 18 ชั่วโมง ปรับได้ด้วย `--min-pm-hours` API ที่ลองไม่คืนค่าบางช่วง ก.ค.–ส.ค. 2026 ระบบเก็บช่องว่างพร้อมสถานะ `api_no_data` [Air4Thai History API ที่ทดสอบ](https://air4thai.pcd.go.th/forweb/getHistoryData.php?stationID=05t&param=PM25&type=hr&sdate=2026-12-07&edate=2026-12-07&stime=00&etime=24)
- IFS ใช้อุณหภูมิรายชั่วโมงหา min/max เมื่อครบ 24 ชั่วโมง วันที่ 1 ม.ค. 2017 เริ่มจาก 07:00 น. ไทยที่สถานีตัวอย่าง โปรแกรม clean เว้นค่ารายวันของ IFS เมื่อชั่วโมงไม่ครบ CAMS Global ครอบคลุมไทยตั้งแต่ ส.ค. 2022 และใช้ค่า CO ที่มีอย่างน้อย 18 ชั่วโมงเป็นค่าเริ่มต้นใน clean [Historical Weather](https://open-meteo.com/en/docs/historical-weather-api) · [Air Quality](https://open-meteo.com/en/docs/air-quality-api)
- FIRMS cache ไฟล์รายปีไว้ที่ `.cache/firms` อ่านจุดจากไทย พม่า ลาว กัมพูชา และมาเลเซียเพื่อให้ครอบคลุมรัศมีข้ามแดน นับจำนวนการตรวจพบในรัศมี 2 และ 20 กม. หลังแปลง UTC เป็นเวลาไทยและเก็บรายชื่อเซนเซอร์ไว้ เพราะ coverage เปลี่ยนตามปี [FIRMS Archive](https://firms.modaps.eosdis.nasa.gov/download/) · [FIRMS Area API](https://firms.modaps.eosdis.nasa.gov/api/area)
- Clean ตรวจตัวเลข ช่วงค่าทางกายภาพ จำนวนชั่วโมง และความสอดคล้องของ min/mean/max พร้อมเก็บธง QC ค่าที่ขาดหรือไม่ผ่าน QC เป็นช่องว่าง ขั้นสร้าง lag และแบ่ง train/test อยู่หลัง clean
