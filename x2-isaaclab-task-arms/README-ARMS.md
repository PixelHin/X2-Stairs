# Stage B 手臂搖擺版（19 關節）

Li 指引：舉左腳同時右手向前、重心移到支撐腳、再舉右腳同時左手向前，上半身全程平衡。
本版把左右肩 pitch／roll 加入策略控制（15→19 關節，obs 244→256），肘／腕／肩 yaw／頭仍鎖定預設姿態。
舊 checkpoint 用權重手術擴展，不用重頭訓練：腿腰權重原封保留，新手臂輸入／輸出權重由零開始，
擴展後第一刻行為與舊策略相同（手臂停在預設姿態），再慢慢學搖擺。

## 重要警告

- **v4 訓練進行中不要覆蓋它正在用的資料夾。** 解壓到獨立資料夾
  `x2-isaaclab-task-arms`，或等 v4 跑完。兩個訓練不要同時跑（VRAM）。
- 底包說明：本包以我方 v4（height_floor 版）為底。Li 目前跑緊的 v4 log 有
  `pelvis_drop`／`stance_knee` 項，與本包的 `height_floor` 不同，兩者不是同一包；
  手術擴展對任何 15 關節 checkpoint 都適用，但獎勵以本包為準。
- 關節順序是 Isaac articulation 交錯順序，肩 pitch 在索引 11、12，肩 roll 在 15、16。
  不要加 preserve_order。

## 步驟（cmd）

解壓到 `C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task-arms`，
把舊資料夾的 `assets\x2_ultra.usd` 複製過來。然後：

```cmd
cd /d C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task-arms
set PYTHONPATH=C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task-arms
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\surgery_expand_arms.py --self-test
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\surgery_expand_arms.py --in ..\x2-isaaclab-task\logs\rsl_rl\x2_walk\<最新run>\<最新model>.pt --out model_arms_init.pt
```

手術輸出應列出 actor／critic 第一層 244→256、actor 最後層 15→19、std 15→19。
Optimizer 狀態會丟棄（形狀變了，Adam 重新開始），迭代數保留。

Smoke（10 迭代）再長訓：

```cmd
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 10 --resume model_arms_init.pt
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 1500 --resume model_arms_init.pt
```

新 log 在 `logs\rsl_rl\x2_walk_arms\`。Smoke log 應見 `Episode_Reward/arm_counter`
和 `arm_deviation`，obs shape 256、action shape 19。

## 獎勵改動（其餘沿用 v4）

- arm_counter 0.3：肩 pitch 與對側腿反相搖擺（左腳前、右手前），封頂、零指令不計。
- arm_deviation -0.2：肩偏離預設姿態平方罰，防風車式亂揮。
- waist_counter 0.3→0.15：真手臂接手反向擺動，腰退居輔助。
- 肩 PD 改 DelayedPD（stiffness 60、damping 2.0，與舊鎖定增益相同，延遲 0–2 步同腿）。

## 驗收（門檻不變）

eval_walk 指令 0.3／0.5：存活 ≥0.90、episode ≥900、前進 ≥3 m／≥5 m、速度誤差 <0.15。
匯出用本包 export_onnx.py（256→19），MuJoCo 用 `scripts\replay_mujoco_arms.py`
（19 關節版，不要用舊 15 關節 replay）：平地行走 >10 秒、pd-scale 0.8／1.0／1.2 全過，
影片看手臂是否與對側腿反相搖擺。若手臂與同側腿同向或向後揮，是肩 pitch 符號假設反了，
回報我改 mdp.py 的 arm_counter_swing 符號。未上真機、不可部署。

## arms-v2 合併更新（2026-12-16）

Li 上傳正在跑的 v4 `mdp.py`／`env_cfg.py` 後合併：

- 新增 `pelvis_drop` 權重 -2.0：骨盆高度 0.66 m 以上罰 0，線性升到 0.50 m 終止線罰 1
  （target_height=0.66、floor=0.50）。
- 新增 `stance_knee`（`stance_knee_bend`）權重 -1.5：支撐腳膝屈曲超過 0.60 rad 的
  超出量（封頂 1）按接觸腳平均罰，擺動膝不罰。膝索引以關節名 lookup
  （`_joint_index`），19 關節下肩關節插入不影響。
- 採用 Li v4 權重：base_height_maintenance 1.5／std 0.10（手臂底包原 1.0／0.12）、
  single_support 0.8（原 1.2）、double_support -0.2（原 -0.4）、
  com_stance 0.5／std 0.10（原 0.8／0.12）。
- 保留手臂底包的 height_floor -30（低於 0.62 m 平方罰），與 pelvis_drop 疊加：
  兩者都在沉降時給梯度，若 smoke 見高度相關罰項過大、episode 明顯變差，
  先把 height_floor 降到 -10 再試，不要同時改其他項。
- waist_counter 維持手臂版 0.15（Li v4 為 0.3，真手臂接手後腰退居輔助）；
  arm_counter 0.3、arm_deviation -0.2 不變。
- Smoke log 應同時見 `Episode_Reward/pelvis_drop`、`stance_knee`、`height_floor`、
  `arm_counter`、`arm_deviation` 五項。

## arms-v3 更新（2026-12-16，Li 影片回饋）

v4 model_6148 實測：eval_walk 指令 0.3 episode 134、存活 0、前進 0.57 m、
橫向漂移 mean 0.38 m、最大傾角 mean 33.9 度；指令 0.5 episode 81、前進 0.55 m。
MuJoCo 影片：小步拖行、踏步時膝頭僵硬、不是向前走而是不斷向右走並轉圈、軀幹傾斜。

v3 改動（19 關節、pelvis_drop、stance_knee、arm_counter 全部保留）：

- 新增 `swing_knee` 權重 1.0：擺動腳（離地）膝屈曲進入 0.6–0.9 rad 滿分，
  0.20 rad（名義直膝）零分線性上升，超過 0.9 後下降、1.3 歸零防過度摺疊。
  支撐膝不獎（stance_knee 仍罰支撐膝超過 0.60），雙腳著地不能刷分。
  落地 Li 指引：踏出腳時膝頭要動、帶動整隻腳。
- 航向控制：track_ang_vel_z 1.5→3.0、std 0.25→0.15；新增 `yaw_rate_error`
  權重 -3.0（yaw 角速度誤差平方，封頂 0.25），指數核遠離目標時梯度消失，
  二次項補上；指令 ang_vel_z 收窄 ±0.3→±0.15，先學直走。
- 新增 `lateral_vel` 權重 -4.0：橫向速度誤差平方（封頂 0.25），指令 vy 約 0
  時即罰 |vy|；指令 lin_vel_y 收窄 ±0.1→±0.05。forward_progress 改為沿
  指令方向投影計分，側移不能冒充前進。
- feet_clearance 目標高 0.08→0.10 m、權重 2.0→2.5；feet_air_time 1.5→2.0，
  配合擺動膝屈曲形成真正邁步。
- height_floor -30→-10：height_floor＋pelvis_drop＋base_height_maintenance
  三項高度訊號疊加過強，會壓制屈膝邁步需要的骨盆起伏；pelvis_drop -2.0
  與 maintenance 1.5 保留，沉降梯度仍在。

### v3 步驟（cmd）

解壓到獨立資料夾 `x2-isaaclab-task-arms`（不要覆蓋舊資料夾），複製
`assets\x2_ultra.usd`。權重手術由 v4 model_6148 開始（在舊資料夾）：

```cmd
cd /d C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task-arms
set PYTHONPATH=C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task-arms
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\surgery_expand_arms.py --self-test
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\surgery_expand_arms.py --in ..\x2-isaaclab-task\logs\rsl_rl\x2_walk\2026-12-16_09-28-16\model_6148.pt --out model_arms_init.pt
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 10 --resume model_arms_init.pt
```

Smoke log 應見新項 `Episode_Reward/swing_knee`、`lateral_vel`、`yaw_rate_error`，
連同 pelvis_drop、stance_knee、height_floor、arm_counter、arm_deviation，
obs 256、action 19。Smoke 正常後長訓建議 2000 迭代：

```cmd
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 2000 --resume model_arms_init.pt
```

中途判準（約 750–1000 新迭代）：episode length 向 900 走、error_vel_yaw
由 0.5263 明顯下降、lateral_vel 趨近 0（不再向右漂）、swing_knee 上升
（擺動膝真的屈曲）、feet_clearance 明顯大於 0、base_height 終止下降。
若 swing_knee 高但 episode 不升，可能是屈膝過度或落地不穩，回報 log 再調。

驗收門檻不變：eval_walk 指令 0.3／0.5 存活 ≥0.90、episode ≥900、
前進 ≥3 m／≥5 m、速度誤差 <0.15、橫向漂移應遠小於前進距離；
MuJoCo（replay_mujoco_arms.py）平地行走 >10 秒、pd-scale 0.8／1.0／1.2 全過，
影片看：膝頭踏步屈曲、手臂對側反相、直線向前不轉圈。未上真機、不可部署。
