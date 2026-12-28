# Stage 1 บน Slurm

รันจากโฟลเดอร์หลักของ repo บน shared filesystem ที่รองรับ `flock` สคริปต์ใช้ GPU 1 ตัว
ฝึกทีละโมเดลด้วย `stage1.cli run --resume` ครบ 5 กลุ่มการทดลอง 23 ชุด × 4 folds
รวม 92 คู่ อีก 12 เงื่อนไขใช้ผลเดิมตาม registry มีการฝึกแยกตามพื้นที่และสถานี
ดังนั้นจำนวนโมเดลจริงขึ้นกับข้อมูล ไม่ต้องเปิด Jupyter ค้างไว้

## เตรียมครั้งแรก

```bash
cd ~/pm25-focast/ce-kmitl-capstone-project
git fetch origin
git switch feat/slurm-stage1
sinfo -o "%P %l %G %c %m"
sbatch --test-only stage-1/slurm_all.sh
```

คลัสเตอร์ KMITL ใช้ partition `large` และ account/QoS `advanced` ขอ B200 MIG
`gpu:3g.90gb:1` จำนวน 1 ตัว, 6 CPUs,
RAM 192 GiB และเวลา 5 วันต่อ job หากต้องปรับค่าดังกล่าวให้แก้บรรทัด
`#SBATCH` ในสคริปต์ก่อนเริ่ม เพื่อให้ job ถัดไปใช้ค่าเดียวกัน
คำสั่ง `--test-only` ตรวจคำขอทรัพยากรโดยไม่เริ่มฝึก

โหลดโมดูล Linux ที่มี Python 3.11 หรือ 3.12, CUDA Toolkit พร้อม `nvcc` และ C++ compiler
ที่เข้ากันได้กับ CUDA บนเครื่องที่อนุญาตให้ build ใช้ environment เดิมเมื่อส่งงาน
ค่าเริ่มต้นสำหรับ PyTorch คือ CUDA 12.8 เปลี่ยนได้ด้วย `TORCH_INDEX_URL`
ก่อนติดตั้ง สคริปต์จะคอมไพล์ LightGBM แบบ CUDA ด้วย
หากมี environment พร้อมแล้วให้ตั้ง `STAGE1_PYTHON` เป็น absolute path ของ Python แทน

```bash
bash stage-1/setup_slurm.sh
(cd stage-1 && ../.venv-stage1/bin/python -m stage1.cli validate --config stage1_config.json)
```

ตรวจว่า `gcs.status` เป็น `OBJECTS_PRESENT` สถานะรวม `PREFLIGHT_INCOMPLETE`
เป็นผลปกติของคำสั่งตรวจ metadata เท่านั้น ทุก job ต้องเข้าถึง GCS เพื่อยืนยันข้อมูล F9
แม้มี cache แล้ว ใช้สิทธิ์อ่านของคลัสเตอร์หรือกำหนด `GOOGLE_APPLICATION_CREDENTIALS`
เป็น path ของไฟล์ส่วนตัวนอก repo ที่ compute node อ่านได้ ห้าม commit credentials

## ทดสอบ GPU ก่อนฝึกจริง

```bash
sbatch --time=00:15:00 --mem=32G --job-name=stage1-smoke stage-1/slurm_all.sh --smoke
```

โหมดนี้ใช้ข้อมูลจำลองกับทั้ง 5 โมเดล ไม่อ่าน GCS และไม่ส่งงานต่ออัตโนมัติ
ตรวจผลใน `stage1-all-JOB_ID.log` และ `sacct -X -j JOB_ID --format=JobID,State,ExitCode`
ถ้าใช้ Jupyter kernel ที่ไม่ได้โหลด Slurm module ให้โหลด `slurm/slurm/25.05`
ใน login shell ที่ใช้ส่งงาน หรือกำหนด `SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf`
และเพิ่ม `/cm/local/apps/slurm/current/bin` ใน `PATH` ก่อนใช้คำสั่ง Slurm

## เริ่มหรือต่อจากผลเดิม

```bash
sbatch stage-1/slurm_all.sh artifacts/stage1/full_run
squeue -u "$USER" --name=stage1-all
# แทน JOB_ID ด้วยเลขงานที่ได้จาก sbatch
tail -f stage1-all-JOB_ID.log
```

ใช้คำสั่งเดิมและ path เดิมเมื่อต้องเริ่มต่อเอง ตรวจคิวก่อนส่งซ้ำ
ค่าเริ่มต้นเมื่อไม่ระบุ path คือ `artifacts/stage1/full_run` สคริปต์ล็อกโฟลเดอร์
และตรวจ PyTorch GPU, LightGBM CUDA, ข้อมูล, config, โค้ดฝึก และเวอร์ชันไลบรารี
ใช้ path ใหม่สำหรับการทดลองที่เปลี่ยนค่าเหล่านี้

- ก่อนหมดเวลาประมาณ 5 นาที Slurm ส่ง USR1 ให้ batch shell เพื่อจองงานถัดไปด้วย
  `afterany` และให้ตัวรันหยุดเมื่อฝึกโมเดลปัจจุบันเสร็จ งานถัดไปจะฝึกต่อเฉพาะเมื่อ
  งานก่อนหน้ามีสถานะ `COMPLETED` หรือ `TIMEOUT` และอ่านสถานะได้
- Direct ตรวจ checksum ของโมเดลและผลพยากรณ์แต่ละ horizon ที่เสร็จแล้ว
  Joint บันทึกเมื่อเสร็จทั้ง 7 horizons ถ้าถูกตัดระหว่าง fit จะเริ่ม fit นั้นใหม่
  ไม่มีการต่อกลาง epoch แต่ละ fit ต้องเสร็จภายในเวลาหนึ่ง job
- ค่าเริ่มต้นจำกัด 10 jobs ต่อการส่งหนึ่งครั้ง ปรับได้ด้วย `export STAGE1_MAX_JOBS=20`
  ก่อนส่ง หากครบจำนวนหรือส่งงานถัดไปไม่ได้ ให้ตรวจ log แล้วส่งคำสั่งเดิมต่อเอง
  หากต้องการหยุดทั้งชุด ให้ใช้ `scancel` ตามเลขงานที่กำลังรันและเลขงานที่รออยู่
- ตรวจ `run_manifest.json` ในโฟลเดอร์ผลหลังจบ โดย `COMPLETE` หมายถึงครบทุกคู่
  หากเป็น `PARTIAL` ให้ดู `failures.json` และ `run_index.csv` เช่น สถานีที่ข้อมูลไม่ถึงเกณฑ์
  งานที่จบแบบนี้คืน exit code 2 ดูผลราย fold ใน `metrics_fold_horizon.csv`
  และผลเปรียบเทียบใน `paired_contrasts.csv`

ทดสอบด้วยข้อมูลและคำสั่ง Slurm จำลองได้จาก repo root ด้วย
`python -m pytest -q stage-1/tests` และ `bash stage-1/tests/test_slurm.sh`
