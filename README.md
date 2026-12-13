# Air4Thai station-day pipeline

ชุดข้อมูล PM2.5 หนึ่งแถวต่อสถานีต่อวันตามเวลาไทย ใช้ `station_id` เป็นรหัสสถานี Air4Thai และ `site_id` เลือกพิกัดตามช่วงเวลาของจุดตรวจ

| ข้อมูล | แหล่ง |
|---|---|
| PM2.5 เป้าหมาย | Excel รายวันของ Air4Thai ที่มากับ repo หลังช่วง Excel ดึง History API รายชั่วโมงแล้วเฉลี่ยรายวัน |
| สภาพอากาศ | Open‑Meteo Historical Weather API รุ่น **ECMWF IFS 9 กม.** |
| AOD550 และ CO | CAMS Global Reanalysis EAC4 ผ่าน Copernicus Atmosphere Data Store API |
| จุดความร้อน | NASA FIRMS VIIRS ใช้ไฟล์ย้อนหลังรายปีเมื่อมี และ Area API สำหรับช่วงที่อยู่นอกไฟล์ |

## ตั้งค่าบน VM

    cd /path/to/air4thai-vm-pipeline
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    cp .env.example .env

ใช้ Python 3.10 ขึ้นไป บน GCE ให้ผูก service account ที่มีสิทธิ์อ่าน เขียน และแสดงรายการ object ใน bucket เช่น `roles/storage.objectUser` และกำหนด VM access scope ที่รองรับการเขียน Cloud Storage โปรแกรมใช้ Application Default Credentials ของ VM ตั้งค่าใน `.env` ดังนี้

    PIPELINE_STORE=gs://YOUR-BUCKET/air4thai-v1
    FIRMS_MAP_KEY=YOUR-FIRMS-MAP-KEY

ใช้ prefix แยกสำหรับแต่ละชุดทดลอง ใส่ MAP_KEY สำหรับช่วงที่ดึงจาก FIRMS Area API และตั้ง `CDSAPI_KEY` ใน `.env` หรือ configure `~/.cdsapirc` เพื่อเรียก CAMS EAC4 ต้อง login Copernicus ADS และยอมรับเงื่อนไข dataset ก่อนเรียก API ถ้าใช้ Open‑Meteo แบบเสียเงินให้ตั้ง `OPEN_METEO_API_KEY` ตามสิทธิ์ของบัญชี ทุกขั้นรองรับโฟลเดอร์ local ผ่าน `--store` [Google Cloud ADC](https://cloud.google.com/docs/authentication/provide-credentials-adc) · [CDS API setup](https://cds.climate.copernicus.eu/en/how-to-api) · [CAMS EAC4 dataset](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4) · [NASA FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/area) · [Open‑Meteo limits](https://open-meteo.com/en/pricing)

ถ้า Air4Thai แจ้ง TLS verification failed ให้เรียก `./scripts/air4thai_ca.sh` แล้วนำ path ที่ได้ไปตั้งเป็น `AIR4THAI_CA_BUNDLE` ใน `.env` สคริปต์ประกอบ CA bundle สำหรับ API นี้จาก trust store เดิมและ certificate chain ของ Let's Encrypt

## ทดสอบที่เครื่อง

    PILOT=./data/smoke
    .venv/bin/python -m pipeline --store "$PILOT" backfill --start 2025-03-15 --end 2025-03-16 --stations 05T 36T
    .venv/bin/python -m pipeline --store "$PILOT" integrate --start 2025-03-15 --end 2025-03-16
    .venv/bin/python -m pipeline --store "$PILOT" clean --start 2025-03-15 --end 2025-03-16
    .venv/bin/python -m unittest discover -s tests -v

`--stations` เปลี่ยนขอบเขตของ partition ทั้งวัน ใช้กับ store หรือ GCS prefix สำหรับทดสอบโดยเฉพาะ

## สร้าง dataset สำหรับพยากรณ์ PM2.5

หลังจบ `clean` ให้สร้างตารางรวมทุกสถานีจากไฟล์รายวันใน `PIPELINE_STORE` หรือจากโฟลเดอร์ที่ระบุด้วย `--store`

```powershell
.\venv\Scripts\python.exe -m pipeline dataset --start 2017-01-01 --end 2025-12-31
```

คำสั่งสร้าง `data/dataset/all_stations_daily.csv` และ `all_stations_daily.manifest.json` บนเครื่อง ระบุ `--output` เพื่อเปลี่ยนปลายทางได้ Manifest ระบุคอลัมน์ที่ใช้เป็น feature และจำนวน target ที่มีข้อมูลในแต่ละ horizon ส่วนไฟล์ CSV ใช้ `station_id` ของ Air4Thai และมี `site_id` กับ `segment_id` สำหรับตรวจสอบช่วงต่อเนื่อง

- ยึดวิธีของชุด `preprocess-09-19` สำหรับปฏิทินแบบ sin/cos, lag PM2.5 ที่ 1, 2, 3, 7 และ 14 วัน, lag ตัวแปรอื่นที่ 1, 3 และ 7 วัน, rolling statistics และ differences ค่า rolling รวมวันที่ออกพยากรณ์ จึงใช้ตารางนี้เมื่อข้อมูลของวันนั้นพร้อมแล้ว
- สร้าง `target_pm25_t1` ถึง `target_pm25_t7` จาก PM2.5 ที่วัดได้ในวันอนาคตจริงภายใน segment เดียวกัน ตัด segment เมื่อเปลี่ยนจุดตรวจ ขาดวัน หรือฟื้นจากช่วงที่ตัวแปรหลักขาดอย่างน้อย 3 วัน ค่าว่างของ PM2.5 คงไว้ตามข้อมูลต้นทาง ตารางมี `xgboost_history_valid` และ `tft_history_valid` ตามเกณฑ์เดิมที่ต้องมีประวัติก่อนวันปัจจุบันอย่างน้อย 14 และ 13 วันตามลำดับ
- เติมค่าว่างของตัวแปรอากาศที่เลือกจากค่าล่าสุดได้ถึง 3 วัน และ `co_mean_kgkg` ได้ 1 วันภายใน segment เดียวกัน วิธีนี้ใช้เฉพาะข้อมูลที่ทราบแล้ว ณ วันนั้น คอลัมน์ `_imputed` บันทึกจุดที่เติมค่า
- ชุดใหม่นี้ใช้ `aod550_mean`, `co_mean_kgkg`, `co_9h_max_kgkg`, ทิศลมเด่น และจำนวนจุดความร้อนรัศมี 2 และ 20 กม. ชุด clean ปัจจุบันไม่มี FRP, confidence, การแบ่งจุดความร้อนตามกลางวัน/กลางคืน หรือทิศลม ณ ความเร็วสูงสุด
- ตอนนำไปต่อกับโค้ดเทรนเดิม ให้ใช้รายชื่อ feature จาก manifest และตั้ง validation/test ใหม่ให้ตกอยู่ในช่วงข้อมูลที่เลือก ค่า test เดิมเริ่มในปี 2026 จึงอยู่นอกชุดปี 2017–2025

## รันย้อนหลังและรายวัน

เมื่อกำหนด `PIPELINE_STORE=gs://...` คำสั่งจะเขียนผลไปยัง bucket โดยตรง ตัวอย่างนี้ดึงหนึ่งเดือนแล้วรวมและตรวจคุณภาพ ใช้ช่วงสั้นก่อนรันหลายปี และปรับ `--chunk-days` หรือ `--batch-size` ตามโควตา หากชนโควตาให้รันช่วงเดิมเมื่อโควตากลับมา ระบบข้าม partition ต้นทางที่เขียนสำเร็จแล้ว ส่วน `--force` ใช้ดึงใหม่

    .venv/bin/python -m pipeline backfill --start 2025-01-01 --end 2025-01-31
    .venv/bin/python -m pipeline integrate --start 2025-01-01 --end 2025-01-31
    .venv/bin/python -m pipeline clean --start 2025-01-01 --end 2025-01-31

หลังเปลี่ยน AOD/CO มาเป็น EAC4 ให้ดึง partition CAMS เดิมใหม่ แล้วสร้างตารางรวมและ clean ใหม่ ตัวอย่างครอบคลุมช่วงข้อมูลที่มีใน EAC4:

    .venv/bin/python -m pipeline backfill --sources cams --force --start 2017-01-01 --end 2025-12-31
    .venv/bin/python -m pipeline integrate --start 2017-01-01 --end 2025-12-31
    .venv/bin/python -m pipeline clean --start 2017-01-01 --end 2025-12-31 --min-co-observations 6

หลังเพิ่มตัวแปรสภาพอากาศรายวัน ให้ดึง partition weather ใหม่ แล้วสร้างตารางรวมและ clean ใหม่:

    .venv/bin/python -m pipeline backfill --sources weather --force --start 2017-01-01 --end 2026-12-07
    .venv/bin/python -m pipeline integrate --start 2017-01-01 --end 2026-12-07
    .venv/bin/python -m pipeline clean --start 2017-01-01 --end 2026-12-07

`--sources` เลือกดึงเฉพาะบางแหล่งได้จาก `air4thai weather cams firms` การดึงรายวันเริ่มจากเมื่อวานตามเวลาไทยและเขียนทับ partition ของวันนั้นเพื่อรับข้อมูลที่อัปเดตภายหลัง เรียกสคริปต์นี้จากตัวตั้งเวลาบน VM หรือส่งวันที่เป็น argument เพื่อรันวันเก่าใหม่

    ./scripts/run_daily.sh
    ./scripts/run_daily.sh 2026-12-07

ผลลัพธ์ต่อวันอยู่ที่ `raw/<source>/<YYYY>/<YYYY-MM-DD>.csv`, `integrate/<YYYY>/<YYYY-MM-DD>.csv` และ `clean/<YYYY>/<YYYY-MM-DD>.csv` ตามลำดับ ตารางเป้าหมายมีคีย์ `station_id + date` และจับคู่ตัวแปรด้วย `station_id + site_id + date` การเขียน GCS ใช้ generation precondition ป้องกันการเขียนทับ object ที่เปลี่ยนตั้งแต่ตอนอ่าน generation

## ที่มาและกรณีข้อมูลขาด

- Excel ใน repo ครอบคลุมปี 2017 ถึง 30 มิ.ย. 2026 โปรแกรมสร้างตารางจากสมุดงานและตารางจับคู่ตามต้องการ วันที่ **29 และ 30 มิ.ย. 2021** มีค่าเป้าหมายว่างทุกสถานี และเก็บแถวซ้ำเดิมไว้ใน `air4thai_data/derived/pm25_source_conflicts.csv` เมื่อเพิ่ม Excel ให้รัน `.venv/bin/python air4thai_data/map_stations.py` เพื่ออัปเดต mapping ก่อน [Air4Thai History](https://air4thai.pcd.go.th/webV3/#/History)
- หลังช่วง Excel ค่าเป้าหมายมาจากการเฉลี่ย PM2.5 รายชั่วโมงของ Air4Thai ตามวันไทย ค่าที่ลงเวลา 00:00 เป็นชั่วโมงสิ้นสุดของวันก่อน เก็บจำนวนชั่วโมงและใช้เกณฑ์ขั้นต่ำ 18 ชั่วโมง ปรับได้ด้วย `--min-pm-hours` API ที่ลองไม่คืนค่าบางช่วง ก.ค.–ส.ค. 2026 ระบบเก็บช่องว่างพร้อมสถานะ `api_no_data` [Air4Thai History API ที่ทดสอบ](https://air4thai.pcd.go.th/forweb/getHistoryData.php?stationID=05t&param=PM25&type=hr&sdate=2026-12-07&edate=2026-12-07&stime=00&etime=24)
- สภาพอากาศเก็บเป็นรายวันตามพิกัดสถานี โดยเลือกกริด IFS ที่ใกล้ที่สุดและบันทึกพิกัดกริดที่ API ใช้จริง เก็บ Daily Weather Variables และ Additional Daily Variables ทั้งหมดจาก Historical Weather API ตั้งแต่ 1 ม.ค. 2017; sunrise/sunset เก็บเป็นเวลา และค่าตัวแปรที่ API ไม่มีจะเว้นว่างโดยไม่ทิ้งข้อมูลรายวันอื่น [Historical Weather](https://open-meteo.com/en/docs/historical-weather-api)
- AOD และ CO ใช้ CAMS EAC4 ซึ่งมีข้อมูล 3 ชั่วโมง ความละเอียดกริด 0.75° ตั้งแต่ 1 ม.ค. 2003 ถึง 31 ธ.ค. 2025; AOD ใช้ total aerosol optical depth ที่ 550 nm ส่วน CO ใช้ mass mixing ratio ที่ model level 60 (ชั้นล่างสุด) หน่วย kg/kg จากนั้นแปลงเป็นค่าสรุปรายวันตามเวลาไทย ค่า CO ใช้ `co_mean_kgkg`, `co_max_kgkg`, `co_std_kgkg` และ `co_9h_max_kgkg` (ค่าเฉลี่ยจาก 3 observations ต่อเนื่องกัน) โดย `clean` ต้องมี CO อย่างน้อย 6 จาก 8 observations เป็นค่าเริ่มต้น วันนอกช่วง EAC4 หรือไม่มีค่าที่ใช้ได้จะเว้นค่าไว้ ดาวน์โหลดผ่าน CDS API ต้องมีบัญชี Copernicus และยอมรับเงื่อนไข dataset ก่อน [CAMS EAC4](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4) · [CDS API setup](https://cds.climate.copernicus.eu/en/how-to-api) · [ตัวแปรและการเลือก model level](https://confluence.ecmwf.int/spaces/CKB/pages/83395896/CAMS+Reanalysis+data+documentation)
- FIRMS cache ไฟล์รายปีไว้ที่ `.cache/firms` อ่านจุดจากไทย พม่า ลาว กัมพูชา และมาเลเซียเพื่อให้ครอบคลุมรัศมีข้ามแดน นับจำนวนการตรวจพบในรัศมี 2 และ 20 กม. หลังแปลง UTC เป็นเวลาไทยและเก็บรายชื่อเซนเซอร์ไว้ เพราะ coverage เปลี่ยนตามปี [FIRMS Archive](https://firms.modaps.eosdis.nasa.gov/download/) · [FIRMS Area API](https://firms.modaps.eosdis.nasa.gov/api/area)
- Clean ตรวจตัวเลข ช่วงค่าทางกายภาพ จำนวน observations และความสอดคล้องของ min/mean/max พร้อมเก็บธง QC ค่าที่ขาดหรือไม่ผ่าน QC เป็นช่องว่าง ขั้นสร้าง lag และแบ่ง train/test อยู่หลัง clean
